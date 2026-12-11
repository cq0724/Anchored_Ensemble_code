"""Paired archived analyses and a frozen known-probability diagnostic.

No base model or existing scientific output is changed. All seeds are retained.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_curve(scores, eta, thresholds, cost=20.):
    actions = scores[:, None] >= np.asarray(thresholds)[None, :]
    return np.mean((1-eta[:, None])*actions+cost*eta[:, None]*(~actions), axis=0)


def threshold_curve(scores, y, thresholds, cost=20.):
    # Finite support permits exact aggregation instead of a large rows x cuts matrix.
    positive = np.bincount(scores, weights=y, minlength=len(thresholds)-1)
    negative = np.bincount(scores, weights=1-y, minlength=len(thresholds)-1)
    fp = np.r_[0., np.cumsum(negative)]
    fn = y.sum()-np.r_[0., np.cumsum(positive)]
    return (fp+cost*fn)/len(y)


def known_probability(output):
    config = dict(states=256, source_prevalence=.01, shifts=[0., .6],
        sample_sizes=[128,512,2048,8192], seeds=list(range(50)), cost=20.,
        score_rules=['source_probability','monotone_distortion','ranking_distortion'],
        test_risk='exact finite population, no sampled test set',
        protocol_sha256=digest(ROOT/'research_v2/protocol_review_round3.md'))
    (output/'known_probability_plan.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    x = np.linspace(-4,4,config['states'])
    offset = brentq(lambda b: np.mean(expit(x+b))-.01,-20,0)
    eta_source = expit(x+offset)
    scores = dict(source_probability=eta_source,
        monotone_distortion=expit(.7*logit(eta_source)-.4),
        ranking_distortion=expit(logit(eta_source)+.9*np.sin(7*x)))
    rows = []
    for shift in config['shifts']:
        eta_target = expit(logit(eta_source)+shift)
        bayes_risk = float(np.mean(np.minimum(1-eta_target,20*eta_target)))
        entropy = float(-np.mean(eta_target*np.log(eta_target)+(1-eta_target)*np.log1p(-eta_target)))
        for n in config['sample_sizes']:
            for seed in config['seeds']:
                rng = np.random.default_rng(seed+100000*n)
                state_ids = rng.integers(len(x),size=n)
                labels = rng.binomial(1,eta_source[state_ids])
                selected_actions = {}
                for name,q in scores.items():
                    order = np.argsort(-q,kind='stable')
                    thresholds = np.r_[np.inf,q[order]]
                    inverse = np.empty(len(q),dtype=int); inverse[order]=np.arange(len(q))
                    empirical = threshold_curve(inverse[state_ids],labels,thresholds)
                    # Only observed scores and +inf are legal thresholds, first descending minimum.
                    legal = np.r_[0, np.unique(inverse[state_ids])+1]
                    selected = int(legal[np.argmin(empirical[legal])])
                    tau = thresholds[selected]
                    source_curve = exact_curve(q,eta_source,thresholds)
                    target_curve = exact_curve(q,eta_target,thresholds)
                    delta = float(np.max(np.abs(target_curve-source_curve)))
                    gamma = float(np.max(np.abs(source_curve-empirical)))
                    log_loss = float(-np.mean(eta_target*np.log(q)+(1-eta_target)*np.log1p(-q)))
                    excess = max(0.,log_loss-entropy)
                    threshold_excess = float(target_curve[selected]-target_curve.min())
                    regret = float(target_curve[selected]-bayes_risk)
                    info_term = float(21*np.sqrt(excess/2))
                    bound = info_term+2*delta+2*gamma
                    if regret > bound+1e-12:
                        raise AssertionError('Decision decomposition violated.')
                    selected_actions[name] = q>=tau
                    rows.append(dict(shift=shift,n_threshold=n,seed=seed,score=name,
                        target_prevalence=float(eta_target.mean()),entropy=entropy,
                        excess_log_loss=excess,information_term=info_term,
                        threshold_estimation_error=gamma,source_target_discrepancy=delta,
                        threshold_excess=threshold_excess,bayes_cost=1000*bayes_risk,
                        score_optimal_cost=1000*float(target_curve.min()),
                        empirical_threshold_cost=1000*float(target_curve[selected]),
                        fixed_bayes_threshold_cost=1000*float(exact_curve(q,eta_target,[1/21])[0]),
                        regret=regret,upper_bound=bound,threshold=None if np.isinf(tau) else float(tau)))
                assert np.array_equal(selected_actions['source_probability'],selected_actions['monotone_distortion'])
    df = pd.DataFrame(rows); df.to_csv(output/'known_probability_metrics.csv',index=False)
    df.groupby(['shift','n_threshold','score']).agg(
        mean_cost=('empirical_threshold_cost','mean'),sd_cost=('empirical_threshold_cost','std'),
        fixed_threshold_cost=('fixed_bayes_threshold_cost','mean'),
        optimal_cost=('score_optimal_cost','mean'),excess_log_loss=('excess_log_loss','mean'),
        mean_gamma=('threshold_estimation_error','mean'),discrepancy=('source_target_discrepancy','mean')
        ).reset_index().to_csv(output/'known_probability_summary.csv',index=False)
    return dict(rows=len(df),bound_violations=0,monotone_alert_disagreements=0,offset=offset)


def archived_analysis(source,output):
    df = pd.read_csv(source/'metrics.csv',float_precision='round_trip')
    assert len(df)==2310
    assert np.allclose(df.cost_per_1000,1000*(df.false_positives+df.fn_cost*df.false_negatives)/df.n,atol=1e-10)
    summary = pd.read_csv(source/'summary.csv',float_precision='round_trip')
    assert summary.complete_test_coverage.all()
    comparisons = [('allocation_mean','selector_shared_mean','selector_disjoint_threshold_mean'),
                   ('allocation_se','selector_shared_se','selector_disjoint_threshold_se'),
                   ('se_shared','selector_shared_mean','selector_shared_se'),
                   ('se_disjoint','selector_disjoint_threshold_mean','selector_disjoint_threshold_se')]
    pairs=[];periods=[]
    for effect,left,right in comparisons:
        keys=['dataset','selection_seed','delay','fn_cost']
        a=summary[summary.method==left]; b=summary[summary.method==right]
        merged=a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
        for _,x in merged.iterrows():
            pairs.append(dict(**{k:x[k] for k in keys},effect=effect,reference=left,comparison=right,
                delta_cost=x.cost_per_1000_b-x.cost_per_1000_a,
                delta_fp=int(x.false_positives_b-x.false_positives_a),
                delta_fn=int(x.false_negatives_b-x.false_negatives_a)))
        keys2=keys+['month','cutoff']
        a=df[df.method==left]; b=df[df.method==right]
        merged=a.merge(b,on=keys2,suffixes=('_a','_b'),validate='one_to_one')
        for _,x in merged.iterrows():
            periods.append(dict(**{k:x[k] for k in keys2},effect=effect,
                n=int(x.n_a),delta_cost=x.cost_per_1000_b-x.cost_per_1000_a,
                delta_fp=int(x.false_positives_b-x.false_positives_a),
                delta_fn=int(x.false_negatives_b-x.false_negatives_a)))
    paired=pd.DataFrame(pairs);paired.to_csv(output/'paired_costs.csv',index=False)
    pd.DataFrame(periods).to_csv(output/'paired_period_errors.csv',index=False)
    paired.groupby(['dataset','delay','effect']).agg(
        n=('delta_cost','size'),mean_delta=('delta_cost','mean'),sd_delta=('delta_cost','std'),
        min_delta=('delta_cost','min'),max_delta=('delta_cost','max'),
        mean_delta_fp=('delta_fp','mean'),mean_delta_fn=('delta_fn','mean'),
        negative_count=('delta_cost',lambda s:int((s<0).sum()))
        ).reset_index().to_csv(output/'paired_summary.csv',index=False)
    records=json.loads((source/'selection_records.json').read_text(encoding='utf-8'))
    assert len(records)==40
    choices=[];timings=[]
    for x in records:
        for method,selection in x['selection'].items():
            choices.append(dict(dataset=x['dataset'],cutoff=x['cutoff'],selection_seed=x['selection_seed'],
                method=method,candidate=selection['selected_candidate'],anchor_retained=selection['anchor_retained'],
                gain=selection['gain'],pointwise_se=selection['pointwise_se'],
                selection_score=selection['selection_score'],weight_l1=selection['weight_l1_from_anchor']))
        for method,seconds in x['fit_seconds'].items():
            timings.append(dict(dataset=x['dataset'],cutoff=x['cutoff'],selection_seed=x['selection_seed'],
                method=method,seconds=seconds))
    choice=pd.DataFrame(choices);choice.to_csv(output/'candidate_choices.csv',index=False)
    choice.groupby(['dataset','cutoff','method']).agg(
        n=('anchor_retained','size'),anchor_retained=('anchor_retained','sum'),
        mean_weight_l1=('weight_l1','mean')).reset_index().to_csv(output/'anchor_frequency.csv',index=False)
    choice.groupby(['dataset','method','candidate']).size().rename('count').reset_index().to_csv(output/'candidate_frequency.csv',index=False)
    timing=pd.DataFrame(timings);timing.to_csv(output/'combination_timings.csv',index=False)
    timing.groupby(['dataset','method']).agg(n=('seconds','size'),median_seconds=('seconds','median'),
        q25_seconds=('seconds',lambda s:float(s.quantile(.25))),q75_seconds=('seconds',lambda s:float(s.quantile(.75)))
        ).reset_index().to_csv(output/'combination_timing_summary.csv',index=False)
    return dict(source_metric_rows=len(df),paired_rows=len(paired),period_pair_rows=len(periods),
                candidate_choice_rows=len(choice),timing_rows=len(timing))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'reference_results/common_pool')
    parser.add_argument('--output',type=Path,default=ROOT/'results/probability_analysis')
    parser.add_argument('--known-probability-only', action='store_true',
                        help='Run the synthetic diagnostic without archived results.')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    source_names = () if args.known_probability_only else ('metrics.csv', 'summary.csv', 'selection_records.json')
    identity=dict(source={name:digest(args.source/name) for name in source_names},
        code_sha256=digest(__file__),protocol_sha256=digest(ROOT/'research_v2/protocol_review_round3.md'))
    (args.output/'analysis_plan.json').write_text(json.dumps(identity,indent=2),encoding='utf-8')
    result={} if args.known_probability_only else archived_analysis(args.source,args.output)
    result['known_probability']=known_probability(args.output)
    result['new_base_models_trained']=False
    result['new_real_source_evaluated']=False
    (args.output/'analysis_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
