import sys
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_benchmark as bench
from bank import cohort_indices, split_indices
from decision import candidate_weights, select_methods
from models import Encoder, OfficialTabM, parameter_list


class StrongProtocolTests(unittest.TestCase):
    def test_summary_serializes_numpy_integer_group_keys(self):
        root, _ = self.fixture()
        task = root/'tasks'/'Base_seed42_delay0'
        task.mkdir(parents=True)
        rows = []
        for method, fp in [(bench.PROPOSED, 11), ('convex_stacking', 10)]:
            for month in [5, 6, 7]:
                rows.append(dict(dataset='Base', seed=np.int64(42), delay=np.int64(0),
                                 month=month, scenario='cost_20', method=method, n=1000,
                                 false_positives=fp, false_negatives=5, fn_cost=20,
                                 pr_auc=.2, raw_pr_auc=.2, brier=.01, fpr_gap=.02,
                                 fraud_rate=.01, recall=.5, fpr=fp/990))
        pd.DataFrame(rows).to_csv(task/'metrics.csv', index=False)
        bench.summarize(root)
        status = json.loads((root/'target_status.json').read_text())
        self.assertEqual(status['primary_conditions'], 1)
        detail = status['primary_conditions_detail'][0]
        self.assertEqual(detail['seed'], 42)
        self.assertEqual(detail['delay'], 0)
        self.assertAlmostEqual(detail['relative_cost_regret'], 111/110-1)
        self.assertTrue(detail['within_2_percent'])

    def fixture(self):
        (bench.ROOT/'.tmp').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=bench.ROOT/'.tmp')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        path = root/'demo.csv'
        bench.core.demo(path)
        return root, pd.read_csv(path)

    def test_equal_training_budget_and_historical_cohorts(self):
        _, df = self.fixture()
        for cutoff in [2, 3, 4, 5, 6]:
            for regime in ['recent', 'pooled']:
                ids = cohort_indices(df, cutoff, regime, 1000, 42)
                self.assertEqual(len(ids), 1000)
                self.assertEqual(len(np.unique(ids)), 1000)
                self.assertLessEqual(df.loc[ids, 'month'].max(), cutoff-2)
                if regime == 'recent':
                    self.assertEqual(df.loc[ids, 'month'].nunique(), 1)
        with self.assertRaises(ValueError):
            cohort_indices(df, 2, 'recent', 10000, 42)
        full = cohort_indices(df, 4, 'full', 1000, 42)
        self.assertGreater(len(full), 1000)
        self.assertEqual(set(df.loc[full, 'month']), {0, 1, 2})

    def test_feature_encoder_does_not_fit_unknown_categories(self):
        train = pd.DataFrame({'cat': ['A', 'B'], 'number': [1., 3.], 'constant': [1, 1]})
        encoder = Encoder().fit(train)
        numerical, categorical = encoder.arrays(pd.DataFrame({'cat': ['NEW'], 'number': [np.nan], 'constant': [100]}))
        self.assertEqual(categorical[0, 0], 0)
        self.assertEqual(numerical[0, 0], 2.)
        self.assertNotIn('constant', encoder.nums)

    def test_author_search_space_bounds_and_determinism(self):
        a, b = parameter_list('baf_lgbm', 100, 42), parameter_list('baf_lgbm', 100, 42)
        self.assertEqual(a, b)
        for p in a:
            self.assertTrue(20 <= p['n_estimators'] <= 10000)
            self.assertTrue(3 <= p['max_depth'] <= 30)
            self.assertTrue(.02 <= p['learning_rate'] <= .1)
            self.assertIn(p['boosting_type'], ['gbdt', 'goss'])

    def test_hyperparameter_and_meta_halves_disjoint(self):
        left, right = split_indices(np.arange(1001), 42)
        self.assertFalse(set(left)&set(right))
        self.assertEqual(set(left)|set(right), set(range(1001)))

    def test_risk_selector_includes_single_and_uniform_controls(self):
        rng = np.random.default_rng(42)
        signal = rng.normal(size=1200)
        y = rng.binomial(1, expit(signal-2))
        p = np.column_stack([expit(signal-2), expit(rng.normal(size=len(y))-2)])
        controls, details = select_methods(p, y, 42, 'cost', 20, .05, bench.core.choose_threshold, split_indices)
        for weights in controls.values():
            self.assertGreaterEqual(weights.min(), -1e-8)
            self.assertAlmostEqual(weights.sum(), 1.)
        self.assertLessEqual(details['crossfit_meta_risk'], details['single_meta_risk'])
        np.testing.assert_array_equal(candidate_weights(2, 42)[:2], np.eye(2))

    def test_official_tabm_inference_averages_probabilities_not_logits(self):
        import torch
        class TwoMembers(torch.nn.Module):
            def forward(self, xn, xc):
                return torch.tensor([-2., 1.]).reshape(1, 2, 1).expand(len(xn), 2, 1)
        adapter = OfficialTabM({}, 42, 1, 1, 1, 'cpu')
        adapter.device, adapter.model = 'cpu', TwoMembers()
        actual = adapter._predict_arrays(np.ones((3, 1), dtype=np.float32), np.empty((3, 0), dtype=np.int64))
        np.testing.assert_allclose(actual, np.full(3, (expit(-2)+expit(1))/2), rtol=1e-6)

    def test_future_labels_cannot_change_past_method_selection(self):
        root, df = self.fixture()
        args = Namespace(models=['fake'], costs=[20], fprs=[], test_months=[5, 6, 7], save_scores=False,
                         train_budget=1000, trials=1, tabm_trials=1, sample_per_month=0)

        def banks_for(frame):
            banks = {}
            for cutoff in range(2, 7):
                for regime in ['pooled', 'recent']:
                    scores = pd.DataFrame({'row_id': frame.index, 'probability': expit(frame.signal.to_numpy()*(1+.02*cutoff)-2.5)})
                    banks[(cutoff, f'fake_{regime}')] = (scores, {})
            return banks

        first, second = root/'first', root/'second'
        first.mkdir()
        second.mkdir()
        bench.evaluate_task(df, 'Demo', 42, 0, args, banks_for(df), first)
        changed = df.copy()
        mask = changed.month == 7
        changed.loc[mask, 'fraud_bool'] = 1-changed.loc[mask, 'fraud_bool']
        changed.loc[mask, 'signal'] *= -10
        bench.evaluate_task(changed, 'Demo', 42, 0, args, banks_for(changed), second)
        a, b = pd.read_csv(first/'metrics.csv'), pd.read_csv(second/'metrics.csv')
        columns = ['method', 'month', 'scenario', 'weights', 'threshold', 'false_positives', 'false_negatives']
        pd.testing.assert_frame_equal(a.loc[a.month < 7, columns].reset_index(drop=True), b.loc[b.month < 7, columns].reset_index(drop=True))
        self.assertTrue((a.threshold_month < a.month).all())


if __name__ == '__main__':
    unittest.main()
