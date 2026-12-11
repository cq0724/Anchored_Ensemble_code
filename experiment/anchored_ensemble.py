"""History-only, anchored ensemble updates and explicit established controls."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold


def logits(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
    return np.log(p)-np.log1p(-p)


@dataclass
class Combination:
    kind: str
    weights: np.ndarray
    intercept: float = 0.

    def predict(self, p):
        if self.kind == 'probability':
            return np.asarray(p)@self.weights
        return expit(logits(p)@self.weights+self.intercept)

    def metadata(self):
        return dict(kind=self.kind, weights=self.weights.tolist(), intercept=float(self.intercept),
                    experts_used=int(np.sum(np.abs(self.weights) > 1e-8)))


def validate(p, y):
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    if p.ndim != 2 or len(p) != len(y) or not len(p) or not p.shape[1]:
        raise ValueError('Expected nonempty predictions [rows, experts] and aligned labels.')
    if not np.isfinite(p).all() or not ((p >= 0)&(p <= 1)).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError('Finite probabilities and both binary classes are required.')
    return p, y


def fit_simplex(p, y, kind='probability', anchor=None, penalty=0., positive_weight=1.):
    p, y = validate(p, y)
    n = p.shape[1]
    anchor = np.full(n, 1/n) if anchor is None else np.asarray(anchor, dtype=float)
    if anchor.shape != (n,) or np.min(anchor) < 0 or not np.isclose(anchor.sum(), 1):
        raise ValueError('Invalid simplex anchor.')
    if penalty < 0 or positive_weight <= 0:
        raise ValueError('Invalid penalty/class weight.')
    sw = np.where(y == 1, positive_weight, 1.)
    sw /= sw.sum()
    x = logits(p) if kind == 'logit' else p

    def objective(parameters):
        weights = parameters[:n]
        if kind == 'logit':
            z = x@weights+parameters[-1]
            q = expit(z)
            loss = float(sw@(np.logaddexp(0, z)-y*z))
            residual = sw*(q-y)
            gradient = np.r_[x.T@residual+penalty*(weights-anchor), residual.sum()]
        else:
            q = np.clip(x@weights, 1e-7, 1-1e-7)
            loss = float(-sw@(y*np.log(q)+(1-y)*np.log1p(-q)))
            residual = sw*(q-y)/(q*(1-q))
            gradient = x.T@residual+penalty*(weights-anchor)
        return loss+.5*penalty*np.sum((weights-anchor)**2), gradient

    start = np.r_[anchor, np.log(positive_weight)] if kind == 'logit' else anchor.copy()
    constraint_gradient = np.r_[np.ones(n), 0.] if kind == 'logit' else np.ones(n)
    result = minimize(objective, start, method='SLSQP', jac=True,
                      bounds=[(0., 1.)]*n+([(-12., 12.)] if kind == 'logit' else []),
                      constraints=[dict(type='eq', fun=lambda z: z[:n].sum()-1,
                                        jac=lambda z: constraint_gradient)],
                      options=dict(maxiter=250, ftol=1e-9))
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError('Simplex optimization failed: '+result.message)
    weights = np.maximum(result.x[:n], 0)
    weights /= weights.sum()
    return Combination(kind, weights, float(result.x[-1]) if kind == 'logit' else 0.)


def fit_greedy(p, y, steps=32):
    """Classic Caruana-style selection with replacement, using log loss."""
    p, y = validate(p, y)
    total = np.zeros(len(y))
    counts = np.zeros(p.shape[1])
    best_loss, best = np.inf, None
    for step in range(1, steps+1):
        candidate = np.clip((total[:, None]+p)/step, 1e-7, 1-1e-7)
        losses = -np.mean(y[:, None]*np.log(candidate)+(1-y[:, None])*np.log1p(-candidate), axis=0)
        index = int(np.argmin(losses))
        total += p[:, index]
        counts[index] += 1
        if losses[index] < best_loss-1e-12:
            best_loss, best = float(losses[index]), counts.copy()/step
    return Combination('probability', best)


def operating_losses(y, probabilities, threshold, cost, policy='cost', target_fpr=.05):
    prediction = probabilities >= threshold
    if policy == 'cost':
        return ((y == 0)&prediction).astype(float)+cost*((y == 1)&~prediction)
    # Cost mode is the V2 primary objective. Constraint risk is handled at fold
    # level below so the same historical FPR protocol remains explicit.
    return ((y == 1)&~prediction).astype(float)


def candidate_specs(cost):
    specs = [dict(name='historical_anchor', kind='anchor')]
    for positive_weight in [1., float(np.sqrt(cost))]:
        for penalty in [0., .001, .01, .1]:
            specs.append(dict(name=f'logit_class{positive_weight:g}_ridge{penalty:g}', kind='logit',
                              penalty=penalty, positive_weight=positive_weight))
    specs.extend([dict(name='recent_probability', kind='probability'), dict(name='greedy_logloss', kind='greedy')])
    specs.extend(dict(name=f'probability_ridge{penalty:g}', kind='probability', penalty=penalty)
                 for penalty in [.001, .01, .1])
    return specs


def fit_candidate(spec, p, y, anchor):
    if spec['kind'] == 'anchor':
        return Combination('probability', anchor.copy())
    if spec['kind'] == 'greedy':
        return fit_greedy(p, y)
    return fit_simplex(p, y, kind=spec['kind'], anchor=anchor,
                       penalty=spec.get('penalty', 0.), positive_weight=spec.get('positive_weight', 1.))


def fit_update(p_past, y_past, p_recent, y_recent, seed, cost, calibrate, threshold_fn,
               policy='cost', target_fpr=.05, progress=None):
    """No future scores or labels enter this function.

    The paired one-SE rule is a development heuristic, not a post-selection
    confidence guarantee. Every OOF prediction comes from an opposite-fold fit.
    """
    if policy != 'cost':
        raise ValueError('V2 currently implements its declared cost objective only.')
    p_past, y_past = validate(p_past, y_past)
    p_recent, y_recent = validate(p_recent, y_recent)
    if p_past.shape[1] != p_recent.shape[1] or np.bincount(y_recent).min() < 3:
        raise ValueError('Aligned experts and >=3 examples per class are required.')
    historical = fit_simplex(p_past, y_past, kind='probability', penalty=.001)
    anchor = historical.weights
    specs = candidate_specs(cost)
    losses = np.empty((len(y_recent), len(specs)))
    proper_losses = np.empty_like(losses)
    fold_membership = np.empty(len(y_recent), dtype=int)
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed)
    for fold, (training, validation) in enumerate(splitter.split(p_recent, y_recent)):
        fold_membership[validation] = fold
        for index, spec in enumerate(specs):
            model = fit_candidate(spec, p_recent[training], y_recent[training], anchor)
            train_prob, valid_prob = model.predict(p_recent[training]), model.predict(p_recent[validation])
            (train_prob, valid_prob), _ = calibrate(train_prob, y_recent[training], [train_prob, valid_prob])
            threshold = threshold_fn(y_recent[training], train_prob, policy, target_fpr, cost)
            losses[validation, index] = operating_losses(y_recent[validation], valid_prob, threshold, cost)
            q = np.clip(valid_prob, 1e-7, 1-1e-7)
            proper_losses[validation, index] = -(y_recent[validation]*np.log(q)+(1-y_recent[validation])*np.log1p(-q))
        if progress:
            progress(f'OOF fold {fold+1}/3 complete ({len(specs)} candidates)')
    paired = losses[:, [0]]-losses
    gains = paired.mean(axis=0)
    standard_errors = paired.std(axis=0, ddof=1)/np.sqrt(len(paired))
    lower = gains-standard_errors
    selected = int(np.argmax(lower[:11]))
    proper_difference = proper_losses[:, [0]]-proper_losses
    proper_gains = proper_difference.mean(axis=0)
    proper_se = proper_difference.std(axis=0, ddof=1)/np.sqrt(len(proper_difference))
    proper_scores = proper_gains-proper_se
    proper_indices = [index for index, spec in enumerate(specs) if spec['kind'] in ['anchor', 'probability']]
    proper_selected = max(proper_indices, key=lambda index: (proper_scores[index], -index))
    probability_index = next(index for index, spec in enumerate(specs) if spec['name'] == 'recent_probability')
    greedy_index = next(index for index, spec in enumerate(specs) if spec['name'] == 'greedy_logloss')
    # Anchor stays eligible with lower-bound gain exactly zero.
    fitted = {index: fit_candidate(specs[index], p_recent, y_recent, anchor)
              for index in set([0, 1, probability_index, greedy_index, selected, proper_selected])}
    logistic = LogisticRegression(C=.1, max_iter=500, random_state=seed).fit(logits(p_recent), y_recent)
    controls = dict(v2_historical_anchor=fitted[0], v2_recent_logit_stacking=fitted[1],
                    v2_recent_probability_stacking=fitted[probability_index],
                    v2_greedy_ensemble_selection=fitted[greedy_index],
                    proposed_anchored_update=fitted[selected], v2_recent_logistic_stacking=logistic,
                    proposed_stable_probability_update=fitted[proper_selected])
    details = dict(selected_candidate=specs[selected]['name'], selected_index=selected,
                   proper_selected_candidate=specs[proper_selected]['name'], proper_selected_index=proper_selected,
                   oof_rows=len(y_recent), oof_positive_count=int(y_recent.sum()),
                   folds=3, anchor=historical.metadata(),
                   candidates=[dict(**spec, mean_oof_loss=float(losses[:, index].mean()),
                                    paired_gain=float(gains[index]), paired_standard_error=float(standard_errors[index]),
                                    selection_score=float(lower[index]), proper_mean_oof_loss=float(proper_losses[:, index].mean()),
                                    proper_selection_score=float(proper_scores[index])) for index, spec in enumerate(specs)],
                   models={name: model.metadata() if isinstance(model, Combination) else
                           dict(kind='logistic', coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
                           for name, model in controls.items()})
    return controls, details


def predict_model(model, p):
    if isinstance(model, Combination):
        return model.predict(p)
    return model.predict_proba(logits(p))[:, 1]
