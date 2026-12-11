"""Frozen-V2 ablations using historical inputs only."""
import numpy as np

from anchored_ensemble import Combination, fit_candidate, fit_simplex, fit_update


def fit_evidence_models(past, y_past, recent, y_recent, selection_seed, cost,
                        calibrate, threshold_fn, include_ablations=False, progress=None):
    models, detail = fit_update(past, y_past, recent, y_recent, selection_seed, cost,
                                calibrate, threshold_fn, progress=progress)
    if not include_ablations:
        return models, detail
    anchor = np.asarray(detail['anchor']['weights'])
    specs = detail['candidates'][:11]
    # Additional OOF statistics are not passed into the model constructor.
    def fit(index):
        spec = {key: value for key, value in specs[index].items()
                if key in ['name', 'kind', 'penalty', 'positive_weight']}
        return fit_candidate(spec, recent, y_recent, anchor)

    no_ridge = [index for index, spec in enumerate(specs) if spec.get('penalty', 0.) == 0.]
    no_class_weight = [index for index, spec in enumerate(specs) if spec.get('positive_weight', 1.) == 1.]
    choose = lambda indices, metric: max(indices, key=lambda index: (specs[index][metric], -index))
    indices = dict(ablation_no_shrinkage=choose(no_ridge, 'selection_score'),
                   ablation_no_uncertainty_correction=choose(range(len(specs)), 'paired_gain'),
                   ablation_no_class_reweighting=choose(no_class_weight, 'selection_score'))
    for name, index in indices.items():
        models[name] = fit(index)
    models['ablation_no_weight_update_logit'] = Combination('logit', anchor.copy())
    models['ablation_fixed_recent_ridge_0p1'] = fit_simplex(recent, y_recent, kind='logit', anchor=anchor, penalty=.1)
    # This is a fixed-rule fit, not leaky CV with an anchor fitted on OOF labels.
    models['ablation_fixed_stale_ridge_0p1'] = fit_simplex(past, y_past, kind='logit', anchor=anchor, penalty=.1)
    detail['ablation_selection'] = {name: specs[index]['name'] for name, index in indices.items()}
    detail['ablation_fit_rows'] = dict(past=len(y_past), recent=len(y_recent), sample_size_matched=False)
    detail['models'].update({name: model.metadata() for name, model in models.items() if name.startswith('ablation_')})
    return models, detail
