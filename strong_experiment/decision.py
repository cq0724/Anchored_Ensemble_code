"""Candidate decision method and transparent ensemble/selection controls."""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, log_loss


def candidate_weights(n, seed, count=32):
    if n < 1:
        raise ValueError('Empty expert pool.')
    rng = np.random.default_rng(seed)
    weights = [*np.eye(n), np.full(n, 1/n)]
    for concentration in [.1, 1., 10.]:
        weights.extend(rng.dirichlet(np.full(n, concentration), size=count//3))
    return np.asarray(weights)


def crossfit_risk(y, p, halves, policy, cost, fpr, threshold_fn):
    """Thresholds are fitted on the opposite meta-validation half, never test."""
    total = 0.
    for train, valid in [halves, halves[::-1]]:
        t = threshold_fn(y[train], p[train], policy, fpr, cost)
        pred = p[valid] >= t
        yy = y[valid]
        if policy == 'cost':
            loss = np.sum(pred & (yy == 0))+cost*np.sum(~pred & (yy == 1))
        else:
            fp_rate = np.mean(pred[yy == 0])
            recall = np.mean(pred[yy == 1])
            # Constraint breaches are penalized only on past meta-validation.
            loss = len(valid)*((1-recall)+10*max(0., fp_rate-fpr))
        total += loss
    return total/len(y)


def select_methods(probabilities, y_meta, seed, policy, cost, fpr, threshold_fn, split_fn):
    """Every method sees the same tuned model pool and historical labels.

    TRE is a candidate adaptation, not an established novel/SOTA algorithm.
    Its extra weight-search budget is explicitly recorded for fair comparisons.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y_meta)
    n = p.shape[1]
    halves = split_fn(np.arange(len(y)), seed)
    if any(len(np.unique(y[h])) < 2 for h in halves):
        raise ValueError('Meta-validation halves need both classes.')
    weights = candidate_weights(n, seed)
    risks = [crossfit_risk(y, p@w, halves, policy, cost, fpr, threshold_fn) for w in weights]
    best_index = min(range(len(weights)), key=lambda i: (risks[i], -average_precision_score(y, p@weights[i]), i))
    single = min(range(n), key=lambda i: (risks[i], -average_precision_score(y, p[:, i]), i))
    ap_best = int(np.argmax([average_precision_score(y, p[:, i]) for i in range(n)]))
    # Ordinary convex probability stacking is a real, separate ensemble control.
    def objective(w):
        q = np.clip(p@w, 1e-7, 1-1e-7)
        return float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))+.001*np.sum((w-1/n)**2))
    fit = minimize(objective, np.full(n, 1/n), method='SLSQP', bounds=[(0, 1)]*n,
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum()-1}], options={'maxiter': 300, 'ftol': 1e-10})
    if not fit.success:
        raise RuntimeError('Convex stacking optimization failed: '+fit.message)
    controls = dict(uniform_ensemble=np.full(n, 1/n),
                    validation_ap_single=np.eye(n)[ap_best],
                    validation_risk_single=np.eye(n)[single],
                    convex_stacking=fit.x,
                    proposed_temporal_risk_ensemble=weights[best_index])
    return controls, dict(weight_candidates=len(weights), selected_index=best_index,
                          crossfit_meta_risk=risks[best_index],
                          single_meta_risk=risks[single],
                          meta_logloss_by_expert=[log_loss(y, np.clip(p[:, i], 1e-7, 1-1e-7), labels=[0, 1]) for i in range(n)])
