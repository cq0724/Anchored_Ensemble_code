"""Checkpointed, score-only review revision on inspected BAF/ULB data.

No downloads, installations, base training, or silent missing-expert substitution.
Each result carries its exact test coverage; incomplete coverage exits nonzero.
"""
import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from run_cached_improvement import ROOT
from evaluate_saved_scores import bench, signature_for, verify_evaluation_source
from cached_data import resolve_cached_base
from bank import atomic_json, split_indices
from anchored_ensemble import Combination, fit_simplex
from review_update import fit_review_models, score_review_models


def load_baf(run=None, data_file=None, base_seed=42):
    if run is None:
        candidates = [p for p in (ROOT/'results/strong_benchmark').glob('*/plan.json')
            for q in [json.loads(p.read_text(encoding='utf-8'))]
            if q.get('datasets') == ['Base'] and q.get('seeds') == [base_seed] and not q.get('demo') and not q.get('sample_per_month')]
        if not candidates:
            raise FileNotFoundError(f'No full Base single-seed{base_seed} plan; run the training-repeat entry first.')
        run = max(candidates, key=lambda p: p.stat().st_mtime).parent
    run = Path(run).resolve()
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8'))
    if plan['datasets'] != ['Base'] or plan['seeds'] != [base_seed] or plan['sample_per_month']:
        raise ValueError('Expected a full Base bank for exactly the requested base seed.')
    verify_evaluation_source(run, plan)
    path = resolve_cached_base(plan, ROOT, data_file)
    if bench.digest(path) != plan['inputs'][0]['sha256']:
        raise ValueError('BAF input SHA256 differs from original run.')
    frame = bench.core.read_data(path, 0, 42)
    sources = {k:v for k,v in plan['sources'].items() if not k.endswith(('decision.py', 'run_benchmark.py'))}
    fingerprint = hashlib.sha256(json.dumps(dict(sources=sources, packages=plan['packages'],
        input=plan['inputs'][0]['sha256'], sample=plan['sample_per_month']), sort_keys=True).encode()).hexdigest()
    banks, identities, absent, memo = {}, {}, {}, {}
    for cutoff in [2, 3, 4, 5, 6]:
        absent[cutoff] = []
        for family in plan['models']:
            for regime in plan['regimes']:
                signature = signature_for(frame, plan, fingerprint, base_seed, cutoff, family, regime)
                identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
                key = cutoff, family+'_'+regime
                identities[key] = identity
                folder = run.parent/'model_bank'/identity
                if any(not (folder/name).is_file() for name in ['metadata.json','SUCCESS.json','scores.parquet']):
                    absent[cutoff].append(dict(cache_id=identity, family=family, regime=regime)); continue
                if identity not in memo:
                    meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
                    if meta['signature'] != signature:
                        raise ValueError('BAF cache identity mismatch: '+identity)
                    scores = pd.read_parquet(folder/'scores.parquet')
                    np.testing.assert_array_equal(scores.row_id, frame.index[frame.month >= cutoff-1])
                    if not np.isfinite(scores.probability).all() or not scores.probability.between(0,1).all():
                        raise ValueError('Invalid cached BAF probabilities: '+identity)
                    memo[identity] = scores.set_index('row_id').probability, meta, bench.digest(folder/'scores.parquet')
                banks[key] = memo[identity]
    experts = [family+'_'+regime for family in plan['models'] for regime in plan['regimes']]
    manifest = {str(key): dict(cache_id=identities[key], score_sha256=value[2]) for key, value in banks.items()}
    return frame, banks, identities, absent, experts, dict(dataset='BAF', original_run=str(run),
        original_plan_sha256=bench.digest(run/'plan.json'), input_sha256=plan['inputs'][0]['sha256'],
        split_seed=base_seed, caches=manifest)


def load_ulb(run=None, data_file=None, base_seed=42):
    from external_temporal import prepare_data
    from run_ulb_external import resolve_ulb
    if run is None:
        candidates = []
        for path in (ROOT/'results/external_temporal').glob('*/plan.json'):
            plan = json.loads(path.read_text(encoding='utf-8'))
            options = plan.get('options', {})
            if options.get('dataset_name') == 'ULB2013_official_v3' and not options.get('prepare_only') and options.get('seed') == base_seed:
                candidates.append(path)
        if not candidates:
            raise FileNotFoundError('No evaluated ULB source plan for requested base seed.')
        run = max(candidates, key=lambda p: p.stat().st_mtime).parent
    run = Path(run).resolve()
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8'))
    opts = plan['options']
    if opts['dataset_name'] != 'ULB2013_official_v3' or opts['seed'] != base_seed or opts.get('prepare_only'):
        raise ValueError('Expected evaluated official ULB plan for the requested base seed.')
    path, _ = resolve_ulb(data_file, download=False)
    if bench.digest(path) != plan['input_sha256']:
        raise ValueError('ULB input SHA256 differs from original run.')
    frame, mapping, preparation = prepare_data(path, opts['label_col'], opts['time_col'], opts['time_kind'],
        opts['periods'], opts['drop_cols'], opts['drop_exact_duplicates'])
    if preparation != plan['preparation']:
        raise ValueError('ULB preparation differs from saved plan.')
    saved_mapping = pd.read_csv(run/'row_mapping.csv')
    np.testing.assert_array_equal(mapping.source_row, saved_mapping.source_row)
    np.testing.assert_array_equal(mapping.period, saved_mapping.period)
    fingerprint = json.loads((run/'model_bank_identity.json').read_text(encoding='utf-8'))['fingerprint']
    bank_root = run.parent/'model_bank'
    # The saved option may be "auto"; preserve the original resolved device,
    # never resolve it again on the review computer or choose a different bank.
    resolved_device = opts['device']
    if resolved_device == 'auto':
        devices = {m['signature']['device'] for p in bank_root.glob('*/metadata.json')
                   for m in [json.loads(p.read_text(encoding='utf-8'))]
                   if m['signature']['source'] == fingerprint}
        if len(devices) != 1:
            raise ValueError('Original resolved ULB device is ambiguous or missing.')
        resolved_device = devices.pop()
    banks, identities, absent, manifest = {}, {}, {c: [] for c in [2, 3, 4, 5, 6]}, {}
    for cutoff in [2, 3, 4, 5, 6]:
        train_ids = frame.index[frame.month <= cutoff-2].to_numpy()
        tune_ids, _ = split_indices(frame.index[frame.month == cutoff-1], base_seed+cutoff)
        for family in opts['models']:
            signature = dict(source=fingerprint, family=family, cutoff=cutoff,
                train_ids_sha256=hashlib.sha256(train_ids.tobytes()).hexdigest(),
                tune_ids_sha256=hashlib.sha256(tune_ids.tobytes()).hexdigest(),
                trials=opts['tabm_trials'] if family == 'tabm' else opts['trials'], seed=base_seed,
                **{k: opts[k] for k in ['max_trees', 'max_epochs', 'patience', 'tree_patience', 'jobs', 'device']})
            signature['device'] = resolved_device
            identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
            folder = bank_root/identity
            key = cutoff, family
            identities[key] = identity
            if any(not (folder/name).is_file() for name in ['metadata.json', 'SUCCESS.json', 'scores.parquet']):
                absent[cutoff].append(dict(cache_id=identity, family=family))
                continue
            meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
            if meta['signature'] != signature:
                raise ValueError('ULB cache signature mismatch: '+identity)
            scores = pd.read_parquet(folder/'scores.parquet')
            np.testing.assert_array_equal(scores.row_id, frame.index[frame.month >= cutoff-1])
            if not np.isfinite(scores.probability).all() or not scores.probability.between(0, 1).all():
                raise ValueError('Invalid cached ULB probabilities: '+identity)
            digest = bench.digest(folder/'scores.parquet')
            banks[key] = scores.set_index('row_id').probability, meta, digest
            manifest[str(key)] = dict(cache_id=identity, score_sha256=digest)
    return frame, banks, identities, absent, opts['models'], dict(dataset='ULB', original_run=str(run),
        original_plan_sha256=bench.digest(run/'plan.json'), input_sha256=plan['input_sha256'],
        split_seed=base_seed, caches=manifest)


def make_pool(banks, identities, experts, cutoff):
    keys = [(cutoff, family) for family in experts]
    if cutoff != 2:
        keys += [(2, family) for family in experts]
    ids = [identities[key] for key in keys]
    unique = list(dict.fromkeys(ids))
    representatives = [ids.index(identity) for identity in unique]
    names = [('current_' if key[0] == cutoff else 'initial_')+key[1] for key in keys]
    series = [banks[key][0] for key in keys]
    return series, representatives, [unique.index(identity) for identity in ids], [names[i] for i in representatives]


def summarize(output, windows):
    rows = []
    for checkpoint in sorted((output/'tasks').glob('*/SUCCESS.json')):
        folder = checkpoint.parent
        saved = json.loads(checkpoint.read_text(encoding='utf-8'))
        if bench.digest(folder/'metrics.csv') != saved['metrics_sha256']:
            raise ValueError('Checkpoint metric hash mismatch: '+str(folder))
        rows.append(pd.read_csv(folder/'metrics.csv', float_precision='round_trip'))
    if not rows:
        return
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(output/'metrics.csv', index=False)
    result = []
    for key, group in frame.groupby(['dataset', 'selection_seed', 'delay', 'fn_cost', 'method']):
        dataset, seed, delay, cost, method = key
        n = int(group.n.sum())
        periods = sorted(group.month.unique())
        result.append(dict(dataset=dataset, selection_seed=int(seed), delay=int(delay), fn_cost=float(cost), method=method,
            test_periods=','.join(map(str, periods)), complete_test_coverage=set(periods) == {t for d, t, c in windows if d == delay},
            n=n, n_frauds=int(group.n_frauds.sum()), false_positives=int(group.false_positives.sum()),
            false_negatives=int(group.false_negatives.sum()),
            cost_per_1000=float(1000*(group.false_positives+cost*group.false_negatives).sum()/n),
            ap_period_mean=float(group.pr_auc.mean()), brier=float(np.average(group.brier, weights=group.n)),
            log_loss=float(np.average(group.log_loss, weights=group.n)), ece_period_weighted=float(np.average(group.ece, weights=group.n)),
            calibration_decision_disagreements=int(group.calibration_decision_disagreements.sum())))
    pd.DataFrame(result).to_csv(output/'summary.csv', index=False)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['BAF', 'ULB'], default=['BAF', 'ULB'])
    parser.add_argument('--baf-run-dir', type=Path)
    parser.add_argument('--ulb-run-dir', type=Path)
    parser.add_argument('--baf-data-file', type=Path)
    parser.add_argument('--ulb-data-file', type=Path)
    parser.add_argument('--costs', type=float, nargs='+', default=[20.])
    parser.add_argument('--selection-seeds', type=int, nargs='+', default=[42, 7, 123, 2025, 2026])
    parser.add_argument('--base-seed', type=int, default=42)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--allow-partial', action='store_true', help='Diagnostic only; never mark partial coverage complete.')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/review_revision')
    args = parser.parse_args()
    if args.jobs < 1 or any(not np.isfinite(c) or c <= 0 for c in args.costs):
        parser.error('Positive jobs/costs required.')
    if any(seed < 0 or seed > 2**32-10002 for seed in args.selection_seeds):
        parser.error('Selection seed outside supported range.')
    if not 0 <= args.base_seed < 2**31:
        parser.error('Base seed must be in [0, 2**31).')
    for values in [args.datasets, args.costs, args.selection_seeds]:
        if len(values) != len(set(values)):
            parser.error('Repeated dataset/cost/seed.')
    windows = [(delay, month, month-delay-1) for delay in [0, 1] for month in [5, 6, 7]]
    sources = [Path(__file__), ROOT/'experiment/review_update.py', ROOT/'experiment/anchored_ensemble.py',
        ROOT/'experiment/external_temporal.py', ROOT/'experiment/run_cached_improvement.py',
        ROOT/'experiment/evaluate_saved_scores.py', ROOT/'experiment/cached_data.py', ROOT/'experiment/data_access.py',
        ROOT/'experiment/run.py', ROOT/'strong_experiment/run_benchmark.py', ROOT/'strong_experiment/decision.py',
        ROOT/'strong_experiment/bank.py', ROOT/'research_v2/protocol_review_revision.md']
    config = dict(costs=args.costs, datasets=args.datasets, base_seed=args.base_seed, selection_seeds=args.selection_seeds,
        jobs=args.jobs, windows=windows, allow_partial=args.allow_partial, preflight_only=args.preflight_only,
        sources={str(p.relative_to(ROOT)): bench.digest(p) for p in sources},
        python=platform.python_version(), packages={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn']},
        input_overrides={k: str(getattr(args, k)) if getattr(args, k) else None for k in
                         ['baf_run_dir', 'ulb_run_dir', 'baf_data_file', 'ulb_data_file']},
        status='review-driven exploratory diagnostics; inspected data; no independent confirmation',
        base_model_training_enabled=False, new_method_selected_by_test=False)
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir/identity
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'plan.json', config)
    for path in sources:
        target = output/'source_snapshot'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(path.read_bytes())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(),
        logging.FileHandler(output/'run.log', encoding='utf-8')], force=True)
    logging.info('OUTPUT %s', output)
    status = dict(complete=False, datasets={}, independent_confirmation=False, base_models_retrained=False)
    atomic_json(output/'status.json', status)
    for dataset in args.datasets:
        logging.info('Checking %s scores; no model training.', dataset)
        try:
            loaded = load_baf(args.baf_run_dir, args.baf_data_file, args.base_seed) if dataset == 'BAF' else load_ulb(args.ulb_run_dir, args.ulb_data_file, args.base_seed)
        except (ValueError, OSError, RuntimeError) as exc:
            status['datasets'][dataset] = dict(complete=False, error=str(exc))
            logging.error('%s preflight failed: %s', dataset, exc)
            atomic_json(output/'status.json', status)
            continue
        frame, banks, identities, absent, experts, provenance = loaded
        target = output/dataset; target.mkdir(exist_ok=True)
        atomic_json(target/'cache_sources.json', provenance)
        missing = [dict(delay=d, month=t, cutoff=c, banks=absent[2]+absent[c]) for d, t, c in windows if absent[2] or absent[c]]
        atomic_json(target/'missing_windows.json', missing)
        status['datasets'][dataset] = dict(complete=False, missing_windows=missing, preflight_only=args.preflight_only)
        if args.preflight_only:
            status['datasets'][dataset]['complete'] = not missing
            logging.info('%s preflight complete=%s', dataset, not missing)
        elif missing and not args.allow_partial:
            logging.error('%s lacks caches; fitting skipped for this dataset. Other requested datasets continue.', dataset)
        else:
            y = frame.fraud_bool.to_numpy(dtype=int)
            valid_cutoffs = sorted({c for d, t, c in windows if not absent[2] and not absent[c]})
            with threadpool_limits(limits=args.jobs):
                for cutoff in valid_cutoffs:
                    series, reps, aliases, names = make_pool(banks, identities, experts, cutoff)
                    split_seed = provenance['split_seed']
                    _, hid = split_indices(frame.index[frame.month == cutoff-1], split_seed+cutoff)
                    uid, qid = split_indices(frame.index[frame.month == cutoff], split_seed+1000+cutoff)
                    ids = {'past': hid, 'cal': uid, 'threshold': qid}
                    matrices = {key: np.column_stack([series[i].loc[index].to_numpy() for i in reps]) for key, index in ids.items()}
                    for seed in args.selection_seeds:
                        for cost in args.costs:
                            folder = output/'tasks'/f'{dataset}_c{cutoff}_seed{seed}_cost{cost:g}'
                            folder.mkdir(parents=True, exist_ok=True)
                            if (folder/'SUCCESS.json').is_file():
                                check = json.loads((folder/'SUCCESS.json').read_text(encoding='utf-8'))
                                if (check.get('provenance_sha256') == bench.digest(target/'cache_sources.json') and
                                    all(bench.digest(folder/name) == check[key] for name, key in
                                        [('metrics.csv', 'metrics_sha256'), ('selection.json', 'selection_sha256')])):
                                    logging.info('RESUME %s', folder.name); continue
                                raise ValueError('Existing checkpoint changed: '+str(folder))
                            logging.info('FIT %s; H/U/Q frauds=%s/%s/%s', folder.name, y[hid].sum(), y[uid].sum(), y[qid].sum())
                            models, detail = fit_review_models(matrices['past'], y[hid], matrices['cal'], y[uid],
                                seed+cutoff, cost, bench.calibrate, bench.core.choose_threshold, progress=logging.info)
                            # Factorial pool/penalty audit with one analytic-gradient solver.
                            expanded = matrices['past'][:, aliases]
                            for penalty in [.001, .002]:
                                alias_model = fit_simplex(expanded, y[hid], penalty=penalty)
                                weights = np.bincount(aliases, weights=alias_model.weights, minlength=len(reps))
                                models[f'convex_alias_lambda{penalty:g}'] = Combination('probability', weights)
                            models['convex_unique_lambda0.002'] = fit_simplex(matrices['past'], y[hid], penalty=.002)
                            for i, name in enumerate(names):
                                models[name] = Combination('probability', np.eye(len(names))[i])
                            best = int(np.argmax([average_precision_score(y[hid], matrices['past'][:, i]) for i in range(len(names))]))
                            models['historical_ap_single'] = Combination('probability', np.eye(len(names))[best])
                            detail.update(dataset=dataset, cutoff=cutoff, selection_seed=seed, fn_cost=cost,
                                expert_names=names, aliases=aliases, unique_pool_size=len(reps), alias_pool_size=len(aliases),
                                row_partitions={key: dict(n=len(index), n_frauds=int(y[index].sum()),
                                    ids_sha256=hashlib.sha256(np.asarray(index).tobytes()).hexdigest()) for key, index in ids.items()})
                            atomic_json(folder/'selection.json', detail)
                            rows = []
                            for delay, month, _ in [w for w in windows if w[2] == cutoff]:
                                tid = frame.index[frame.month == month].to_numpy()
                                matrices['test'] = np.column_stack([series[i].loc[tid].to_numpy() for i in reps])
                                labels = {key: y[index] for key, index in ids.items()}; labels['test'] = y[tid]
                                scored = score_review_models(models, matrices, labels, cost, bench.calibrate, bench.core.choose_threshold)
                                for row in scored:
                                    row.update(dataset=dataset, selection_seed=seed, base_seed=args.base_seed, delay=delay, month=month,
                                        cutoff=cutoff, fn_cost=cost, independent_confirmation=False,
                                        unique_pool_size=len(reps), total_combination_fit_seconds=detail['total_combination_fit_seconds'])
                                rows.extend(scored)
                            pd.DataFrame(rows).to_csv(folder/'metrics.csv', index=False)
                            atomic_json(folder/'SUCCESS.json', dict(complete=True, metric_rows=len(rows),
                                metrics_sha256=bench.digest(folder/'metrics.csv'), selection_sha256=bench.digest(folder/'selection.json'),
                                provenance_sha256=bench.digest(target/'cache_sources.json')))
                            summarize(output, windows)
                            logging.info('DONE %s; %s rows', folder.name, len(rows))
            status['datasets'][dataset]['complete'] = not missing
        atomic_json(output/'status.json', status)
        del loaded, frame, banks
    summarize(output, windows)
    status['complete'] = all(item['complete'] for item in status['datasets'].values()) and len(status['datasets']) == len(args.datasets)
    atomic_json(output/'status.json', status)
    if status['complete'] and not args.preflight_only:
        selections = [
            json.loads((checkpoint.parent/'selection.json').read_text(encoding='utf-8'))
            for checkpoint in sorted((output/'tasks').glob('*/SUCCESS.json'))
        ]
        atomic_json(output/'selection_records.json', selections)
    logging.info('FINISHED complete=%s %s', status['complete'], output)
    return 0 if status['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
