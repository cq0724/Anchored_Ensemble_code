import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiment'));sys.path.insert(0,str(ROOT/'strong_experiment'))
from review_matched_allocation import equal_class_halves,fit_matched_models
from analyze_review_round3 import exact_curve,threshold_curve
import run_benchmark as bench
import prepare_elliptic_review
from run_review_stream import add_individual_controls
from summarize_review_repeats import eligible
from benchmark_review_updates import selector_only
from review_update import fit_review_models


class RoundThreeTests(unittest.TestCase):
    def test_isolated_timing_selector_matches_research_selector(self):
        rng=np.random.default_rng(71);x=rng.normal(size=120)
        y=np.array([0,1]*60);p=np.column_stack([expit(x),expit(x+rng.normal(size=120))])
        with threadpool_limits(1):
            for mode in ['shared','disjoint_threshold']:
                model,index=selector_only(p,y,p,y,42,20,mode)
                controls,detail=fit_review_models(p,y,p,y,42,20,bench.calibrate,bench.core.choose_threshold,modes=(mode,))
                self.assertEqual(index,detail['selection'][f'selector_{mode}_se']['selected_index'])
                np.testing.assert_allclose(model.predict(p),controls[f'selector_{mode}_se'].predict(p),atol=1e-12)

    def test_repeat_collection_rejects_environment_mixing_and_preflight_runs(self):
        packages={'numpy':'current'}
        plan=dict(base_seed=42,packages=packages,selection_seeds=[42,7,123,2025,2026],costs=[20.],preflight_only=False)
        status={'datasets':{'BAF':{'complete':True}}}
        self.assertTrue(eligible(plan,status,'BAF',42,packages))
        self.assertFalse(eligible(plan,status,'BAF',42,{'numpy':'older'}))
        self.assertFalse(eligible(dict(plan,preflight_only=True),status,'BAF',42,packages))
        self.assertFalse(eligible(plan,status,'BAF',7,packages))

    def test_initial_single_expert_names_have_complete_coverage_without_duplicate_pool_columns(self):
        models={}
        add_individual_controls(models,['current_a','current_b'],['a','b'],2)
        self.assertIs(models['current_a'],models['initial_a'])
        self.assertEqual(len(models['initial_a'].weights),2)
        self.assertEqual(set(models),{'current_a','current_b','initial_a','initial_b'})

    def test_matched_halves_have_identical_class_counts_without_overlap(self):
        y=np.array([0]*21+[1]*7)
        a,b=equal_class_halves(y,42)
        self.assertFalse(np.intersect1d(a,b).size)
        np.testing.assert_array_equal(np.bincount(y[a]),np.bincount(y[b]))
        self.assertEqual(len(a)+len(b),26)
        with self.assertRaises(ValueError):equal_class_halves([0,0,1],1)

    def test_empirical_curve_agrees_with_direct_actions(self):
        q=np.array([.8,.3,.1]);thresholds=np.r_[np.inf,q]
        ids=np.array([0,2,1,0,2]);y=np.array([0,1,1,1,0])
        got=threshold_curve(ids,y,thresholds)
        want=[np.mean((1-y)*(q[ids]>=t)+20*y*(q[ids]<t)) for t in thresholds]
        np.testing.assert_allclose(got,want)

    def test_shift_and_threshold_bound_including_no_alert(self):
        rng=np.random.default_rng(4)
        for _ in range(30):
            q=rng.uniform(.01,.99,30);source=rng.uniform(.01,.5,30);target=rng.uniform(.01,.5,30)
            thresholds=np.r_[np.inf,np.sort(q)[::-1]]
            ids=rng.integers(30,size=40);y=rng.binomial(1,source[ids])
            emp=np.array([np.mean((1-y)*(q[ids]>=t)+20*y*(q[ids]<t)) for t in thresholds])
            a=exact_curve(q,source,thresholds);b=exact_curve(q,target,thresholds)
            kl=np.mean(target*np.log(target/q)+(1-target)*np.log((1-target)/(1-q)))
            regret=b[np.argmin(emp)]-np.mean(np.minimum(1-target,20*target))
            bound=21*np.sqrt(kl/2)+2*np.max(abs(a-b))+2*np.max(abs(a-emp))
            self.assertLessEqual(regret,bound+1e-12)

    def test_both_threshold_allocations_share_exact_same_candidate_fits(self):
        rng=np.random.default_rng(8);x=rng.normal(size=180);y=np.array([0,1]*90)
        predictions=np.column_stack([expit(x),expit(.5*x+.2)])
        calls=[]
        def fitting(spec,p,labels,anchor):
            calls.append(p.copy())
            from anchored_ensemble import Combination
            return Combination('probability',anchor.copy())
        with threadpool_limits(1),patch('review_matched_allocation.fit_candidate',side_effect=fitting):
            models,detail=fit_matched_models(predictions,y,predictions,y,42,20,bench.calibrate,bench.core.choose_threshold)
        # Three outer folds,11 fits each. Both threshold allocations consume each fit.
        self.assertEqual(len(calls),33)
        self.assertEqual(len(models),9)
        for record in detail['fold_allocations']:
            self.assertEqual(record['fit_n'],record['separate_n'])
        self.assertEqual(detail['reuse_distinct_oof_alert_vectors'],1)
        self.assertEqual(detail['separate_distinct_oof_alert_vectors'],1)
        for selection in detail['selection'].values():self.assertEqual(selection['selected_index'],0)


if __name__=='__main__':unittest.main()
