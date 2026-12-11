import sys
import unittest
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import ROOT, Platt, PreparedBinaryClassifier, choose_threshold, demo, make_model, metrics, simulate


class ProtocolTests(unittest.TestCase):
    def test_prediction_does_not_inspect_third_party_sklearn_tags(self):
        from sklearn.preprocessing import StandardScaler

        class LegacyEstimator:
            def __sklearn_tags__(self):
                raise AttributeError("'super' object has no attribute '__sklearn_tags__'")

            def fit(self, x, y):
                self.seen = np.asarray(x).copy()
                return self

            def predict_proba(self, x):
                return np.tile([.7, .3], (len(x), 1))

        pre = StandardScaler()
        model = PreparedBinaryClassifier(pre, LegacyEstimator())
        with self.assertRaises(RuntimeError):
            model.predict_proba([[100.]])
        model.fit([[0.], [2.]], [0, 1])
        np.testing.assert_allclose(model.predict_proba([[100.]]), [[.7, .3]])
        np.testing.assert_allclose(pre.mean_, [1.])

    def test_fpr_with_ties(self):
        y = np.array([0, 0, 0, 0, 1, 1])
        p = np.array([.1, .2, .2, .8, .7, .9])
        t = choose_threshold(y, p, 'fpr', .25, 20)
        self.assertLessEqual(((p >= t) & (y == 0)).sum()/4, .25)
        self.assertEqual(((p >= t) & (y == 1)).sum(), 2)

    def test_cost_optimum(self):
        y = np.array([0, 0, 1, 0, 1, 0])
        p = np.array([.1, .2, .3, .4, .5, .6])
        cost = lambda t: np.sum((p >= t) & (y == 0))+3*np.sum((p < t) & (y == 1))
        t = choose_threshold(y, p, 'cost', .05, 3)
        self.assertEqual(cost(t), min(cost(t0) for t0 in [np.inf, *p]))

    def test_monotone_calibration_threshold_equivalence(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(.01, .99, 500)
        y = rng.binomial(1, p)
        cal = Platt().fit(p, y)
        q = cal.predict(p)
        for policy in ['fpr', 'cost']:
            t1 = choose_threshold(y, p, policy, .05, 20)
            t2 = choose_threshold(y, q, policy, .05, 20)
            np.testing.assert_array_equal(p >= t1, q >= t2)

    def test_unknown_category_and_missing_numeric(self):
        x = pd.DataFrame({'a': [1., 2., np.nan, 4.], 'b': ['A', 'A', 'B', 'B']})
        model = make_model(x, 'lr', 42, 10, 1).fit(x, [0, 0, 1, 1])
        self.assertTrue(np.isfinite(model.predict_proba(pd.DataFrame({'a': [np.nan], 'b': ['NEW']}))).all())

    def test_metrics_cost(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.8, .1, .9, .2])
        result = metrics(y, p, .5, np.array([20, 60, 30, 70]), 20)
        self.assertEqual(result['scenario_cost_per_1000'], 5250)

    def test_future_month_cannot_change_earlier_results(self):
        temp_root = ROOT/'.tmp'
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as folder:
            root = Path(folder)
            path = root/'data.csv'
            demo(path)
            args = Namespace(cap_per_month=0, seed=42, test_start=6, delay=0,
                             train_window=4, seeds=[42], models=['lr'], trees=10,
                             jobs=1, policy='cost', target_fpr=.05, fn_cost=20,
                             save_predictions=False)
            first, second = root/'first', root/'second'
            first.mkdir()
            second.mkdir()
            simulate(path, args, first)
            df = pd.read_csv(path)
            mask = df.month == 7
            df.loc[mask, 'fraud_bool'] = 1-df.loc[mask, 'fraud_bool']
            df.loc[mask, 'signal'] = -df.loc[mask, 'signal']*10
            df.to_csv(path, index=False)
            simulate(path, args, second)
            a, b = pd.read_csv(first/'metrics.csv'), pd.read_csv(second/'metrics.csv')
            cols = ['strategy', 'threshold', 'pr_auc', 'brier', 'fpr', 'recall', 'scenario_cost_per_1000']
            pd.testing.assert_frame_equal(a.loc[a.month == 6, cols].reset_index(drop=True),
                                          b.loc[b.month == 6, cols].reset_index(drop=True))
            static = a.strategy.str.startswith('static')
            self.assertTrue((a.loc[static, 'threshold_month'] == 5).all())
            self.assertTrue((a.labeled_through < a.month).all())


if __name__ == '__main__':
    unittest.main()
