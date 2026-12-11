import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'strong_experiment'))
import review_update as review
import run_benchmark as bench
from run_review_stream import prepare_fixed_stream, main as stream_main
from run_review_training import commands_for

TEST_ROOT = Path(__file__).resolve().parents[2]/'.tmp'
TEST_ROOT.mkdir(exist_ok=True)
assert TEST_ROOT.resolve().parent == Path(__file__).resolve().parents[2]


class ReviewRevisionTests(unittest.TestCase):
    def data(self, seed, n=210):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        y = rng.binomial(1, expit(x-.8))
        p = np.column_stack([expit(x-.8), expit(x+rng.normal(size=n)-.8),
                             expit(rng.normal(size=n)-.8)])
        return p, y

    def test_stratified_halves_are_exhaustive_disjoint_and_both_classes(self):
        y = np.array([1]*3+[0]*19)
        a, b = review.stratified_halves(y, 1)
        self.assertFalse(np.intersect1d(a, b).size)
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(len(y)))
        self.assertEqual(set(y[a]), {0, 1}); self.assertEqual(set(y[b]), {0, 1})
        with self.assertRaises(ValueError):
            review.stratified_halves(np.array([0, 0, 1]), 1)

    def test_disjoint_oof_never_uses_heldout_for_fitting_calibration_or_threshold(self):
        h, yh = self.data(3); u, yu = self.data(4)
        fit_calls, cal_calls, threshold_calls = [], [], []

        def fitting(spec, p, y, anchor):
            fit_calls.append(p.copy()); return review.Combination('probability', anchor.copy())

        def calibration(p, y, targets):
            cal_calls.append(np.asarray(p).copy())
            return targets, dict(kind='identity', coefficient=1., intercept=0.)

        def threshold(y, p, *args):
            threshold_calls.append(np.asarray(p).copy()); return .5

        with threadpool_limits(1), patch.object(review, 'fit_candidate', side_effect=fitting):
            models, detail = review.fit_review_models(h, yh, u, yu, 42, 20, calibration, threshold,
                modes=('disjoint_threshold',))
        splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(u, yu))
        anchor = np.asarray(detail['anchor']['weights'])
        for v, (training, validation) in enumerate(splits):
            left, right = review.stratified_halves(yu[training], 1042+v)
            fit, q = training[left], training[right]
            for j in range(11):
                np.testing.assert_array_equal(fit_calls[v*11+j], u[fit])
                np.testing.assert_allclose(cal_calls[v*11+j], u[fit]@anchor)
                np.testing.assert_allclose(threshold_calls[v*11+j], u[q]@anchor)
            self.assertFalse(set(u[fit, 0]) & set(u[validation, 0]))
            self.assertFalse(set(u[q, 0]) & set(u[validation, 0]))
        for selected in detail['selection'].values():
            self.assertEqual(selected['selected_index'], 0)  # exact ties retain anchor
        self.assertIs(models['convex_standardized'], models['historical_probability_anchor'])

    def test_alias_collapse_preserves_predictions_for_nonuniform_weights(self):
        p, _ = self.data(5)
        aliases = [0, 1, 0, 2, 1]
        w = np.array([.05, .1, .25, .4, .2])
        collapsed = np.bincount(aliases, weights=w, minlength=p.shape[1])
        np.testing.assert_allclose(p[:, aliases]@w, p@collapsed, atol=1e-14)

    def test_test_labels_cannot_change_calibration_or_final_thresholds(self):
        u, yu = self.data(6, 100); q, yq = self.data(7, 100); t, yt = self.data(8, 100)
        models = {'historical_probability_anchor': review.Combination('probability', np.array([1., 0., 0.]))}
        matrices = dict(cal=u, threshold=q, test=t)
        with threadpool_limits(1):
            first = review.score_review_models(models, matrices, dict(cal=yu, threshold=yq, test=yt), 20,
                bench.calibrate, bench.core.choose_threshold)[0]
            second = review.score_review_models(models, matrices, dict(cal=yu, threshold=yq, test=1-yt), 20,
                bench.calibrate, bench.core.choose_threshold)[0]
        for key in ['threshold', 'raw_threshold', 'calibration_coefficient', 'calibration_intercept',
                    'calibration_decision_disagreements']:
            self.assertEqual(first[key], second[key])

    def test_strictly_increasing_map_preserves_empirical_threshold_decisions(self):
        q = np.array([.01, .05, .1, .3, .5, .7, .9])
        yq = np.array([0, 0, 0, 1, 0, 1, 1])
        t = np.array([.02, .06, .1, .2, .3, .4, .8, .95])
        g = lambda p: expit(1.7*np.log(p/(1-p))-.2)
        a = bench.core.choose_threshold(yq, q, 'cost', .05, 20)
        b = bench.core.choose_threshold(yq, g(q), 'cost', .05, 20)
        np.testing.assert_array_equal(q >= a, g(q) >= b)
        np.testing.assert_array_equal(t >= a, g(t) >= b)

    def test_fixed_time_bins_do_not_move_when_future_records_are_appended(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as folder:
            path = Path(folder)/'synthetic_fixture.csv'
            raw = pd.DataFrame(dict(time=[0,9,10,10,19,20], label=[0,1,0,1,0,1], feature=[1,2,3,4,5,6]))
            raw.to_csv(path,index=False)
            frame,mapping,_ = prepare_fixed_stream(path,'label','time','numeric','0',10.,[])
            np.testing.assert_array_equal(frame.month,[0,0,1,1,1,2])
            pd.concat([raw,pd.DataFrame(dict(time=[10000],label=[0],feature=[7]))]).to_csv(path,index=False)
            extended,new_mapping,_ = prepare_fixed_stream(path,'label','time','numeric','0',10.,[])
            np.testing.assert_array_equal(extended.iloc[:6].month,frame.month)
            np.testing.assert_array_equal(new_mapping.iloc[:6].source_row,mapping.source_row)

    def test_new_stream_prepare_only_cannot_be_mistaken_for_completed_experiment(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as folder:
            folder = Path(folder); path = folder/'SYNTHETIC_TEST_ONLY.csv'
            period = np.repeat(np.arange(13),40)
            pd.DataFrame(dict(time=period*100+np.tile(np.arange(40),13),label=np.tile([0,0,1,1],130),
                              feature=np.arange(520))).to_csv(path,index=False)
            argv = ['run_review_stream.py','--data-file',str(path),'--dataset-name','SYNTHETIC_TEST_ONLY',
                '--source-url','https://example.invalid/test-fixture','--label-col','label','--time-col','time',
                '--period-seconds','100','--prepare-only','--output-dir',str(folder/'output')]
            with patch.object(sys,'argv',argv):
                self.assertEqual(stream_main(),0)
            status = json.loads(next((folder/'output').glob('*/status.json')).read_text())
            self.assertTrue(status['prepare_only'])
            self.assertFalse(status['complete'])
            self.assertFalse(status['independent_confirmation_verified'])

    def test_training_repeat_entry_retains_budgets_without_downloading(self):
        train,audit = commands_for('BAF',7,4,'auto',Path('Base.csv'))
        self.assertEqual(train[0],sys.executable)
        self.assertNotIn('--download',train)
        self.assertEqual(train[train.index('--trials')+1],'100')
        self.assertEqual(audit[audit.index('--base-seed')+1],'7')


if __name__ == '__main__':
    unittest.main()
