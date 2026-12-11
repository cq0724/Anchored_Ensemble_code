"""Review-stage diagnostics; original V2 implementation remains unchanged.

All controls use one unique expert pool and the convention .5*lambda*||w-a||².
The disjoint-threshold OOF variant mirrors the final U/Q sample separation.
It remains exploratory on already inspected data, not a replacement SOTA claim.
"""
import time

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from anchored_ensemble import (Combination, candidate_specs, fit_candidate,
                               fit_greedy, fit_simplex, logits, predict_model, validate)


def stratified_halves(y, seed):
    """Disjoint nonempty class-specific halves; never inspect held-out labels."""
    y = np.asarray(y, dtype=int)
    if set(np.unique(y)) != {0, 1} or np.bincount(y).min() < 2:
        raise ValueError('Inner fit/threshold halves require >=2 observations/class.')
    rng = np.random.default_rng(seed)
    left, right = [], []
    for label in [0, 1]:
        ids = rng.permutation(np.flatnonzero(y == label))
        left.extend(ids[::2]); right.extend(ids[1::2])
    return np.sort(left), np.sort(right)


def apply_calibration(raw, calibration):
    raw = np.asarray(raw, dtype=float)
    if calibration['kind'] == 'platt':
        return expit(logits(raw)*calibration['coefficient']+calibration['intercept'])
    return raw


def cost_losses(y, p, threshold, cost):
    y = np.asarray(y)
    action = np.asarray(p) >= threshold
    return ((y == 0) & action).astype(float)+cost*((y == 1) & ~action)


def fit_review_models(p_h, y_h, p_u, y_u, seed, cost, calibrate, threshold_fn,
                      modes=('shared', 'disjoint_threshold'), progress=None):
    p_h, y_h = validate(p_h, y_h)
    p_u, y_u = validate(p_u, y_u)
    if p_h.shape[1] != p_u.shape[1] or np.bincount(y_u).min() < 3:
        raise ValueError('Aligned unique experts and >=3 update examples/class required.')
    if not np.isfinite(cost) or cost <= 0:
        raise ValueError('Positive finite cost required.')
    if not modes or set(modes)-{'shared', 'disjoint_threshold'}:
        raise ValueError('Unknown OOF allocation.')
    started = time.perf_counter()
    anchor = fit_simplex(p_h, y_h, penalty=.001)
    specs = candidate_specs(cost)[:11]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(p_u, y_u))
    models = {'historical_probability_anchor': anchor,
              'uniform_unique': Combination('probability', np.full(p_u.shape[1], 1/p_u.shape[1]))}
    timings = {}

    def add(name, call):
        before = time.perf_counter()
        models[name] = call()
        timings[name] = time.perf_counter()-before

    # A formerly different convex penalty is now exactly the same as the anchor.
    models['convex_standardized'] = anchor
    add('recent_probability', lambda: fit_simplex(p_u, y_u, anchor=anchor.weights))
    add('recent_logit_simplex', lambda: fit_simplex(p_u, y_u, kind='logit', anchor=anchor.weights))
    add('recent_logistic_unconstrained', lambda: LogisticRegression(C=.1, max_iter=500,
        random_state=seed).fit(logits(p_u), y_u))
    add('greedy_logloss', lambda: fit_greedy(p_u, y_u))
    add('fixed_recent_anchor_ridge01', lambda: fit_simplex(p_u, y_u, kind='logit',
        anchor=anchor.weights, penalty=.1))
    add('fixed_historical_anchor_ridge01', lambda: fit_simplex(p_h, y_h, kind='logit',
        anchor=anchor.weights, penalty=.1))
    add('fixed_recent_uniform_ridge01', lambda: fit_simplex(p_u, y_u, kind='logit', penalty=.1))
    models['historical_weights_logit'] = Combination('logit', anchor.weights.copy())
    # Single predetermined batch update, not a full recursive Hedge/DWM system.
    clipped = np.clip(p_u, 1e-7, 1-1e-7)
    expert_logloss = -np.mean(y_u[:, None]*np.log(clipped)+(1-y_u[:, None])*np.log1p(-clipped), axis=0)
    models['batch_exponential_logloss_eta1'] = Combination('probability', softmax(-expert_logloss))
    # Uniform, label-independent subsampling equalizes history and recent sizes.
    rng = np.random.default_rng(seed+10000)
    size = min(len(y_h), len(y_u))
    hi = np.sort(rng.choice(len(y_h), size, replace=False)) if size < len(y_h) else np.arange(size)
    ui = np.sort(rng.choice(len(y_u), size, replace=False)) if size < len(y_u) else np.arange(size)
    add('matched_historical_logit_ridge01', lambda: fit_simplex(p_h[hi], y_h[hi], kind='logit', anchor=anchor.weights, penalty=.1))
    add('matched_recent_logit_ridge01', lambda: fit_simplex(p_u[ui], y_u[ui], kind='logit', anchor=anchor.weights, penalty=.1))
    # All current/initial experts are also scored individually by the runner.
    diagnostics = dict(anchor=anchor.metadata(), candidate_specs=specs, selection={}, fold_allocations=[],
        matched_samples=dict(n=size, historical_frauds=int(y_h[hi].sum()), recent_frauds=int(y_u[ui].sum())),
        penalty_convention='0.5 * lambda * squared Euclidean distance',
        prediction_bank_fixed=True, independent_confirmation=False)
    fitted = {}
    for mode in modes:
        before = time.perf_counter()
        losses = np.empty((len(y_u), len(specs)))
        for fold, (training, heldout) in enumerate(folds):
            if mode == 'shared':
                fitting, threshold_ids = training, training
            else:
                left, right = stratified_halves(y_u[training], seed+1000+fold)
                fitting, threshold_ids = training[left], training[right]
            assert not np.intersect1d(fitting, heldout).size
            assert not np.intersect1d(threshold_ids, heldout).size
            if mode != 'shared':
                assert not np.intersect1d(fitting, threshold_ids).size
            diagnostics['fold_allocations'].append(dict(mode=mode, fold=fold,
                fit_n=len(fitting), fit_frauds=int(y_u[fitting].sum()),
                threshold_n=len(threshold_ids), threshold_frauds=int(y_u[threshold_ids].sum()),
                heldout_n=len(heldout), heldout_frauds=int(y_u[heldout].sum()),
                shared_fit_threshold=mode == 'shared'))
            for j, spec in enumerate(specs):
                model = fit_candidate(spec, p_u[fitting], y_u[fitting], anchor.weights)
                raw_fit, raw_threshold, raw_valid = [predict_model(model, p_u[ids]) for ids in [fitting, threshold_ids, heldout]]
                (tp, vp), _ = calibrate(raw_fit, y_u[fitting], [raw_threshold, raw_valid])
                threshold = threshold_fn(y_u[threshold_ids], tp, 'cost', .05, cost)
                losses[heldout, j] = cost_losses(y_u[heldout], vp, threshold, cost)
            if progress:
                progress(f'{mode} OOF {fold+1}/3 complete')
        paired = losses[:, [0]]-losses
        gains = paired.mean(axis=0)
        errors = paired.std(axis=0, ddof=1)/np.sqrt(len(y_u))
        candidates = [dict(name=s['name'], mean_loss=float(losses[:, j].mean()), gain=float(gains[j]),
                           pointwise_se=float(errors[j])) for j, s in enumerate(specs)]
        for penalty, suffix in [(0., 'mean'), (1., 'se')]:
            selected = int(np.argmax(gains-penalty*errors))
            if selected not in fitted:
                fitted[selected] = fit_candidate(specs[selected], p_u, y_u, anchor.weights)
            name = f'selector_{mode}_{suffix}'
            models[name] = fitted[selected]
            weights = models[name].weights
            diagnostics['selection'][name] = dict(selected_index=selected,
                selected_candidate=specs[selected]['name'], gain=float(gains[selected]),
                pointwise_se=float(errors[selected]), selection_score=float(gains[selected]-penalty*errors[selected]),
                se_multiplier=penalty, anchor_retained=selected == 0,
                weight_l1_from_anchor=float(np.abs(weights-anchor.weights).sum()),
                weight_l2_from_anchor=float(np.linalg.norm(weights-anchor.weights)), candidates=candidates)
        timings['selector_'+mode+'_shared_search_seconds'] = time.perf_counter()-before
    diagnostics['fit_seconds'] = timings
    diagnostics['total_combination_fit_seconds'] = time.perf_counter()-started
    diagnostics['models'] = {name: model.metadata() if isinstance(model, Combination) else
        dict(kind='unconstrained_logistic', coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
        for name, model in models.items()}
    return models, diagnostics


def probability_metrics(y, p, threshold, cost):
    y, p = np.asarray(y), np.asarray(p)
    action = p >= threshold
    fp, fn = int(np.sum(action & (y == 0))), int(np.sum(~action & (y == 1)))
    q = np.clip(p, 1e-7, 1-1e-7)
    bins = np.minimum((np.clip(p, 0, 1)*10).astype(int), 9)
    ece = sum(np.sum(bins == k)*abs(float(p[bins == k].mean()-y[bins == k].mean()))
              for k in range(10) if np.any(bins == k))/len(y)
    return dict(n=len(y), n_frauds=int(y.sum()), false_positives=fp, false_negatives=fn,
        cost_per_1000=1000*(fp+cost*fn)/len(y), pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
        log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))), ece=float(ece),
        recall=float(action[y == 1].mean()), fpr=float(action[y == 0].mean()),
        threshold=None if not np.isfinite(threshold) else float(threshold),
        no_alert_threshold=bool(np.isposinf(threshold)))


def score_review_models(models, matrices, labels, cost, calibrate, threshold_fn):
    """Final thresholds use Q; no test label participates in fitting/selection."""
    rows = []
    anchor_test = predict_model(models['historical_probability_anchor'], matrices['test'])
    for name, model in models.items():
        raw_u, raw_q, raw_t = [predict_model(model, matrices[key]) for key in ['cal', 'threshold', 'test']]
        before = time.perf_counter()
        samples = []
        for _ in range(3):
            start = time.perf_counter(); predict_model(model, matrices['test']); samples.append(time.perf_counter()-start)
        (q, t), cal = calibrate(raw_u, labels['cal'], [raw_q, raw_t])
        tau = threshold_fn(labels['threshold'], q, 'cost', .05, cost)
        raw_tau = threshold_fn(labels['threshold'], raw_q, 'cost', .05, cost)
        raw_action, calibrated_action = raw_t >= raw_tau, t >= tau
        row = dict(method=name, calibration_kind=cal['kind'], calibration_coefficient=cal['coefficient'],
            calibration_intercept=cal['intercept'], raw_threshold=None if not np.isfinite(raw_tau) else float(raw_tau),
            raw_no_alert_threshold=bool(np.isposinf(raw_tau)),
            calibration_decision_disagreements=int(np.sum(raw_action != calibrated_action)),
            calibration_q_decision_disagreements=int(np.sum((raw_q >= raw_tau) != (q >= tau))),
            raw_threshold_cost_per_1000=float(1000*cost_losses(labels['test'], raw_t, raw_tau, cost).mean()),
            mean_abs_score_change_from_anchor=float(np.abs(raw_t-anchor_test).mean()),
            combination_prediction_ms_per_1000=float(1e6*np.median(samples)/len(raw_t)),
            calibration_and_scoring_seconds=time.perf_counter()-before)
        row.update(probability_metrics(labels['test'], t, tau, cost))
        rows.append(row)
    return rows
