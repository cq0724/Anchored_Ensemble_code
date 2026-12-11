import sys
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anchored_ensemble
import evidence_models
import paper_evidence as study


class EvidenceTests(unittest.TestCase):
    def data(self, seed, n):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=n)
        p = np.column_stack([expit(z-1), expit(z+rng.normal(size=n)-1), expit(rng.normal(size=n)-1)])
        return p, rng.binomial(1, expit(z-1))

    def folder(self):
        root = Path(__file__).resolve().parents[2]/'.tmp'
        root.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_ablation_additions_do_not_change_frozen_full_model(self):
        p, y = self.data(1, 300)
        r, yr = self.data(2, 420)
        with threadpool_limits(limits=1):
            old, _ = anchored_ensemble.fit_update(p, y, r, yr, 46, 20, study.bench.calibrate, study.bench.core.choose_threshold)
            with patch.object(evidence_models, 'fit_simplex', wraps=evidence_models.fit_simplex) as spy:
                new, detail = evidence_models.fit_evidence_models(p, y, r, yr, 46, 20, study.bench.calibrate,
                                                                  study.bench.core.choose_threshold, include_ablations=True)
        np.testing.assert_array_equal(old[study.PROPOSED].predict(r), new[study.PROPOSED].predict(r))
        np.testing.assert_array_equal(spy.call_args_list[-2].args[0], r)
        np.testing.assert_array_equal(spy.call_args_list[-1].args[0], p)
        self.assertEqual(len([name for name in new if name.startswith('ablation_')]), 6)
        self.assertEqual(detail['ablation_fit_rows']['past'], 300)

    def test_paired_counts_preserve_joint_losses_and_sample_size(self):
        y = np.array([0, 1, 0, 1])
        predictions = {study.PROPOSED: np.array([.9, .9, .1, .1]),
                       **{reference: np.array([.1, .9, .1, .9]) for reference in study.REFERENCES}}
        counts = study.paired_counts(y, predictions, {name: .5 for name in predictions}, 20,
                                    dict(selection_seed=42, delay=0, month=5, fn_cost=20))
        frame = pd.DataFrame(counts)
        for _, group in frame.groupby('reference'):
            self.assertEqual(group['count'].sum(), len(y))
            self.assertEqual((group.loss_difference*group['count']).sum(), 21)

    def test_checkpoint_rejects_corrupted_completed_metrics(self):
        folder = self.folder()
        path = folder/'metrics.csv'
        path.write_text('n\n100\n')
        study.atomic_json(folder/'SUCCESS.json', dict(files={'metrics.csv': study.bench.digest(path)}))
        self.assertTrue(study.checkpoint_valid(folder))
        path.write_text('n\n200\n')
        with self.assertRaisesRegex(RuntimeError, 'corrupt'):
            study.checkpoint_valid(folder)

    def test_summary_weights_months_and_keeps_single_repeat_sd_missing(self):
        output = self.folder()
        rows = []
        for month, n, fp in [(5, 100, 1), (6, 300, 9)]:
            for method in [study.PROPOSED]+study.REFERENCES:
                rows.append(dict(selection_seed=42, delay=0, fn_cost=20, method=method, month=month, n=n,
                                 n_frauds=10, false_positives=fp, false_negatives=1, pr_auc=.2,
                                 active_experts=2, meta_prediction_ms_per_1000=.1))
        study.summarize(pd.DataFrame(rows), pd.DataFrame(), output, [42], 20, 20261019)
        summary = pd.read_csv(output/'summary_by_selection_seed.csv')
        self.assertTrue(np.allclose(summary.cost_per_1000, 125.))
        stability = pd.read_csv(output/'update_fold_stability.csv')
        self.assertTrue(stability.cost_std.isna().all())

    def test_incomplete_seed_is_not_pooled_with_complete_month_coverage(self):
        output = self.folder()
        rows = []
        for seed, months in [(42, [5, 6]), (7, [5])]:
            for month in months:
                for method in [study.PROPOSED]+study.REFERENCES:
                    rows.append(dict(selection_seed=seed, delay=0, fn_cost=20, method=method, month=month, n=100,
                                     n_frauds=10, false_positives=1, false_negatives=1, pr_auc=.2,
                                     active_experts=2, meta_prediction_ms_per_1000=.1))
        study.summarize(pd.DataFrame(rows), pd.DataFrame(), output, [42, 7], 20, 20261019,
                        windows=[(0, 5, 4), (0, 6, 5)])
        stability = pd.read_csv(output/'update_fold_stability.csv')
        self.assertTrue((stability.selection_repetitions == 1).all())
        self.assertTrue((stability.missing_or_incomplete_selection_seeds == '[7]').all())
        self.assertTrue((~stability.all_requested_repeats_complete).all())

    def test_constant_paired_differences_have_exact_conditional_interval(self):
        output = self.folder()
        metrics = pd.DataFrame([dict(selection_seed=42, delay=0, fn_cost=20, method=method, month=5, n=100,
                                    n_frauds=10, false_positives=1, false_negatives=1, pr_auc=.2,
                                    active_experts=2, meta_prediction_ms_per_1000=.1)
                                for method in [study.PROPOSED]+study.REFERENCES])
        counts = pd.DataFrame([dict(selection_seed=42, delay=0, fn_cost=20, reference=reference,
                                   month=5, loss_difference=1., count=100) for reference in study.REFERENCES])
        study.summarize(metrics, counts, output, [42], 20, 20261019)
        intervals = pd.read_csv(output/'conditional_paired_bootstrap.csv')
        self.assertTrue((intervals.conditional_ci_low == 1000).all())
        self.assertTrue((intervals.conditional_ci_high == 1000).all())


if __name__ == '__main__':
    unittest.main()
