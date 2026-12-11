import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from data_access import resolve_paths
from grid_experiment import temporal_blocks
from run_suite import aggregate, completed_run


class GridTests(unittest.TestCase):
    def test_offline_cache_precedence_and_latest_version(self):
        (run.ROOT/'.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run.ROOT/'.tmp') as temp:
            root = Path(temp)
            for version in [2, 10]:
                folder = root/'cache'/'datasets'/'sgpjesus'/'bank-account-fraud-dataset-neurips-2022'/'versions'/str(version)
                folder.mkdir(parents=True)
                (folder/'Base.csv').write_text('month,fraud_bool\n0,1\n')
            chosen = resolve_paths(['Base'], root/'data', root/'results', True, root/'cache')
            self.assertEqual(chosen[0].parent.name, '10')
            (root/'data').mkdir()
            (root/'data'/'Base.csv').write_text('month,fraud_bool\n0,0\n')
            chosen = resolve_paths(['Base'], root/'data', root/'results', True, root/'cache')
            self.assertEqual(chosen[0].parent.name, 'data')

    def test_grid_causal_scores_and_matched_initial_model(self):
        (run.ROOT/'.tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run.ROOT/'.tmp') as temp:
            root = Path(temp)
            path = root/'Demo.csv'
            run.demo(path)
            args = Namespace(cap_per_month=0, seed=42, test_start=4, initial_cutoff=2, delay=0,
                             train_window=4, seeds=[42], models=['lr'], trees=10, jobs=1,
                             policy='cost', target_fpr=.05, fn_cost=20,
                             cost_grid=[10, 20, 50, 100], fpr_grid=[.01, .05, .1],
                             save_scores=True, save_predictions=False)
            original, future, delayed = [root/name for name in ['original', 'future', 'delayed']]
            for p in [original, future, delayed]:
                p.mkdir()
            with patch.object(run, 'make_model', wraps=run.make_model) as fit_factory:
                run.simulate(path, args, original)
                # Initial plus four rolling fits, rather than a fit per scenario/strategy.
                self.assertEqual(fit_factory.call_count, 5)
            result = pd.read_csv(original/'metrics.csv')
            self.assertEqual(len(result), 168)
            self.assertFalse(result.duplicated(['model', 'seed', 'month', 'strategy', 'scenario']).any())
            self.assertTrue((result.labeled_through < result.month).all())
            for month in range(4, 8):
                scores = pd.read_parquet(original/f'scores_lr_42_{month}.parquet')
                for _, row in result[result.month == month].iterrows():
                    pred = scores[row.probability_space].to_numpy() >= row.threshold
                    label = scores.label.to_numpy()
                    fp = np.sum(pred & (label == 0))
                    fn = np.sum(~pred & (label == 1))
                    self.assertEqual(fp, row.false_positives)
                    self.assertEqual(fn, row.false_negatives)
                    self.assertAlmostEqual((fp+row.fn_cost*fn)*1000/len(label), row.scenario_cost_per_1000)
            df = pd.read_csv(path)
            mask = df.month == 7
            df.loc[mask, 'fraud_bool'] = 1-df.loc[mask, 'fraud_bool']
            df.loc[mask, 'signal'] *= -10
            df.to_csv(path, index=False)
            run.simulate(path, args, future)
            changed = pd.read_csv(future/'metrics.csv')
            cols = ['month', 'scenario', 'strategy', 'threshold', 'pr_auc', 'brier', 'false_positives', 'false_negatives']
            pd.testing.assert_frame_equal(result.loc[result.month < 7, cols].reset_index(drop=True),
                                          changed.loc[changed.month < 7, cols].reset_index(drop=True))
            run.demo(path)
            args.delay = 1
            run.simulate(path, args, delayed)
            for month in range(4, 8):
                a = pd.read_parquet(original/f'scores_lr_42_{month}.parquet')
                b = pd.read_parquet(delayed/f'scores_lr_42_{month}.parquet')
                np.testing.assert_allclose(a.raw, b.raw, rtol=1e-12, atol=1e-12)
            later = pd.read_csv(delayed/'metrics.csv')
            self.assertFalse(later.loc[later.month == 4, 'has_new_labels'].any())
            self.assertTrue(later.loc[later.month >= 5, 'has_new_labels'].all())
            # A partial output must never be considered a completed resumable task.
            self.assertIsNone(completed_run(root, 168))
            task_run = root/'task_run'
            (task_run/'Demo').mkdir(parents=True)
            result.to_csv(task_run/'Demo'/'metrics.csv', index=False)
            delayed_run = root/'delayed_run'
            (delayed_run/'Demo').mkdir(parents=True)
            later.to_csv(delayed_run/'Demo'/'metrics.csv', index=False)
            aggregate(root, {'delay0': task_run, 'delay1': delayed_run})
            self.assertTrue((root/'updated_months_summary.csv').exists())
            matched = pd.read_csv(root/'matched_delay_comparison.csv')
            self.assertEqual(len(matched), 3*7*6)
            self.assertEqual(set(matched.month), {5, 6, 7})
            (task_run/'SUCCESS.json').write_text('{"complete": true}')
            self.assertEqual(completed_run(root, 168), task_run)
            result.iloc[:-1].to_csv(task_run/'Demo'/'metrics.csv', index=False)
            self.assertIsNone(completed_run(root, 168))


if __name__ == '__main__':
    unittest.main()
