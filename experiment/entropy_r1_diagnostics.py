"""Local first-revision diagnostics on the frozen Elliptic prediction bank."""
import importlib.metadata
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from run_review_revision import ROOT, bench
from run_review_stream import prepare_fixed_stream
from bank import split_indices
from review_update import fit_review_models
from anchored_ensemble import fit_simplex, predict_model
from benchmark_review_updates import selector_only


OUTPUT = ROOT / 'results/entropy_r1/diagnostics'
RULES = ['historical_probability_anchor', 'selector_shared_se', 'recent_logistic_unconstrained']
FOLD_SEEDS = [42, 7, 123, 2025, 2026]
COST = 20.


def errors(y, alert):
    return int((alert & (y == 0)).sum()), int((~alert & (y == 1)).sum())


def threshold(y, p):
    return bench.core.choose_threshold(y, p, 'cost', .05, COST)


def boot_risk(y, p, sample_counts, rng):
    order = np.argsort(-p, kind='stable')
    end = np.r_[np.flatnonzero(np.diff(p[order])) + 1, len(p)] - 1
    take = np.r_[np.inf, p[order][end]]
    strata = [np.flatnonzero(y == label) for label in (0, 1)]
    for _ in range(200):
        draw = np.concatenate([rng.choice(ids, n, replace=True) for ids, n in zip(strata, sample_counts)])
        weighted = np.bincount(draw, minlength=len(y))[order]
        ordered_y = y[order]
        fp = np.r_[0, np.cumsum(weighted * (ordered_y == 0))[end]]
        tp = np.r_[0, np.cumsum(weighted * ordered_y)[end]]
        risk = fp * len(strata[0]) / sample_counts[0] + COST * (sample_counts[1] - tp) * len(strata[1]) / sample_counts[1]
        legal = np.r_[True, np.diff(np.r_[0, np.cumsum(weighted)[end]]) > 0]
        yield take[np.argmin(np.where(legal, risk, np.inf))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path,
                        help='Completed seed-42 Elliptic run containing plan.json and bank_provenance.json.')
    parser.add_argument('--timing-only', action='store_true')
    args = parser.parse_args()
    source = args.run_dir.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'data/elliptic_review_v1/elliptic_local_labeled.csv'
    plan = json.loads((source / 'plan.json').read_text(encoding='utf-8'))
    options = plan['options']
    if (options['dataset_name'] != 'Elliptic_local93_v1' or options['base_seed'] != 42 or
            set(options['models']) != {'lightgbm', 'xgboost', 'catboost', 'tabm'}):
        parser.error('Use the primary seed-42 Elliptic run with all four model families.')
    assert bench.digest(path) == plan['input_sha256']
    frame, _, _ = prepare_fixed_stream(path, 'label', 'time_step', 'numeric', '1', 7., ['txId'], 'dataset_step')
    provenance = json.loads((source / 'bank_provenance.json').read_text(encoding='utf-8'))
    scores, folders = {}, {}
    for key, meta in provenance.items():
        cutoff, family = key.split(':')
        folder = source.parent / 'model_bank' / meta['cache_id']
        assert bench.digest(folder / 'scores.parquet') == meta['scores_sha256']
        assert bench.digest(folder / 'metadata.json') == meta['metadata_sha256']
        values = pd.read_parquet(folder / 'scores.parquet')
        np.testing.assert_array_equal(values.row_id, frame.index[frame.month >= int(cutoff)-1])
        scores[int(cutoff), family] = values.set_index('row_id').probability
        folders[int(cutoff), family] = folder
    y = frame.fraud_bool.to_numpy(dtype=int)
    families = plan['options']['models']
    delay_rows, calibration_rows, stress_rows, timing_rows = [], [], [], []
    with threadpool_limits(limits=4):
        for t in [4, 5, 6]:
            c = t-1
            features = [k for k in frame if k not in ('fraud_bool', 'month')]
            _, h = split_indices(frame.index[frame.month == c-1], 42+c)
            u, q = split_indices(frame.index[frame.month == c], 1042+c)
            test = frame.index[frame.month == t].to_numpy()
            columns = [(c, k) for k in families] + [(2, k) for k in families]
            matrix = lambda ids: np.column_stack([scores[k].loc[ids].to_numpy() for k in columns])
            p_h, p_test = matrix(h), matrix(test)
            print(f'Elliptic group {t}: availability and threshold diagnostics', flush=True)
            for replicate in ([] if args.timing_only else [101, 202, 303, 404, 505]):
                draws = np.random.default_rng(replicate+c).random(len(frame))
                for scheme, probabilities in [('All available', (1., 1.)), ('Stochastic', (.65, .65)),
                                               ('Class-dependent', (.80, .35))]:
                    retained = draws < np.take(probabilities, y)
                    ui, qi = u[retained[u]], q[retained[q]]
                    p_u, p_q = matrix(ui), matrix(qi)
                    models, details = fit_review_models(p_h, y[h], p_u, y[ui], replicate+c, COST,
                        bench.calibrate, bench.core.choose_threshold, modes=('shared',))
                    for name in RULES:
                        raw_u, raw_q, raw_t = [predict_model(models[name], p) for p in (p_u, p_q, p_test)]
                        (p1, p2), _ = bench.calibrate(raw_u, y[ui], [raw_q, raw_t])
                        tau = threshold(y[qi], p1)
                        fp, fn = errors(y[test], p2 >= tau)
                        delay_rows.append(dict(period=t, seed=replicate, scenario=scheme, method=name,
                            n=len(test), q_frauds=int(y[qi].sum()), u_frauds=int(y[ui].sum()), fp=fp, fn=fn,
                            selected_anchor=details['selection']['selector_shared_se']['anchor_retained']))
                        if scheme != 'All available' or replicate != 101:
                            continue
                        for variant, threshold_q, target_p in [('Raw', raw_q, raw_t), ('Platt', p1, p2),
                                ('Platt with target log-odds shift +0.6', p1, expit(logit(np.clip(p2,1e-7,1-1e-7))+.6))]:
                            fixed = target_p >= 1/21
                            empirical = target_p >= threshold(y[qi], threshold_q)
                            k = max(1, int(.05*len(test)))
                            top = np.zeros(len(test), dtype=bool)
                            top[np.argsort(-target_p, kind='stable')[:k]] = True
                            for name_tau, alert in [('Fixed 1/21', fixed), ('Source threshold', empirical), ('Top 5%', top)]:
                                fp, fn = errors(y[test], alert)
                                calibration_rows.append(dict(period=t, rule=name, score=variant, decision=name_tau,
                                    fp=fp, fn=fn, n=len(test), alerts=int(alert.sum())))
                        if name == 'selector_shared_se':
                            q_frauds = int(y[qi].sum())
                            for frac in [1., .25]:
                                limit = max(1, int(np.floor(q_frauds*frac)))
                                rng = np.random.default_rng(31007+t)
                                for j, btau in enumerate(boot_risk(y[qi], p1, (len(qi)-q_frauds, limit), rng)):
                                    afp, afn = errors(y[test], p2 >= btau)
                                    stress_rows.append(dict(period=t, frac=frac, draw=j, n=len(test),
                                        q_positive_draws=limit, alerts=int((p2>=btau).sum()),
                                        cost=1000*(afp+COST*afn)/len(test)))
            estimators = []
            for key in columns:
                folder = folders[key]
                meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
                estimators.append(joblib.load(folder / f'best_trial_{meta["best_trial"]}.joblib'))
            batches = [frame.loc[ids, features] for ids in [h,u,q,test]]
            for rep in range(3):
                for rule in np.random.default_rng(42+c+rep).permutation(['Selector', 'Fixed anchored logit']):
                    start = time.perf_counter()
                    p0,p1,p2,p3 = [np.column_stack([m.predict(x) for m in estimators]) for x in batches]
                    base_end = time.perf_counter()
                    if rule == 'Selector':
                        model,_ = selector_only(p0,y[h],p1,y[u],42+c,COST,'shared')
                    else:
                        anchor = fit_simplex(p0,y[h],penalty=.001)
                        model = fit_simplex(p1,y[u],kind='logit',anchor=anchor.weights,penalty=.1)
                    raw = [predict_model(model,p) for p in (p1,p2,p3)]
                    (cal_q,cal_test),_ = bench.calibrate(raw[0],y[u],raw[1:])
                    alerts = cal_test >= threshold(y[q],cal_q)
                    end = time.perf_counter()
                    for matrix_actual, ids in zip([p0,p1,p2,p3],[h,u,q,test]):
                        np.testing.assert_allclose(matrix_actual, matrix(ids), rtol=.0001, atol=1e-6)
                    timing_rows.append(dict(period=t, rep=rep, method=rule, n=len(test), base_seconds=base_end-start,
                        update_and_alert_seconds=end-base_end, total_seconds=end-start, alerts=int(alerts.sum())))
            for name,data in [('availability',delay_rows),('calibration',calibration_rows),
                              ('threshold_stress',stress_rows),('timing',timing_rows)]:
                if data:
                    pd.DataFrame(data).to_csv(OUTPUT / f'{name}.csv', index=False)
    print(f'Wrote {len(delay_rows)} delay runs, {len(calibration_rows)} calibration rows, {len(stress_rows)} stress rows and {len(timing_rows)} timing calls.',flush=True)
    (OUTPUT/'status.json').write_text(json.dumps({'complete':True,'source_plan_sha256':bench.digest(source/'plan.json'),
        'packages':{s:importlib.metadata.version(s) for s in ['numpy','pandas','scipy','scikit-learn','torch']}},indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
