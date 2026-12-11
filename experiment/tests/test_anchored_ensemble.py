import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'strong_experiment'))
import anchored_ensemble as ensemble
import run_benchmark as bench


class AnchoredEnsembleTests(unittest.TestCase):
    def data(self, seed, rows=360):
        rng = np.random.default_rng(seed)
        signal = rng.normal(size=rows)
        y = rng.binomial(1, expit(signal-1.8))
        p = np.column_stack([expit(signal-1.8), expit(signal+rng.normal(size=rows)-1.8),
                             expit(rng.normal(size=rows)-1.8)])
        return p, y

    def test_simplex_and_greedy_preserve_probability_bounds(self):
        p, y = self.data(42)
        for model in [ensemble.fit_simplex(p, y), ensemble.fit_simplex(p, y, kind='logit'), ensemble.fit_greedy(p, y)]:
            self.assertAlmostEqual(model.weights.sum(), 1.)
            self.assertGreaterEqual(model.weights.min(), 0.)
            prediction = model.predict(p)
            self.assertTrue(np.isfinite(prediction).all())
            self.assertTrue(((prediction >= 0)&(prediction <= 1)).all())

    def test_every_oof_candidate_excludes_its_validation_rows(self):
        past, y_past = self.data(3)
        recent, y_recent = self.data(4)
        specs = ensemble.candidate_specs(20)
        with threadpool_limits(limits=1), patch.object(ensemble, 'fit_candidate', wraps=ensemble.fit_candidate) as spy:
            controls, details = ensemble.fit_update(past, y_past, recent, y_recent, 42, 20,
                                                    bench.calibrate, bench.core.choose_threshold)
        calls = spy.call_args_list
        for fold, (training, validation) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(recent, y_recent)):
            for index in range(len(specs)):
                _, fitting_p, fitting_y, _ = calls[fold*len(specs)+index].args
                np.testing.assert_array_equal(fitting_p, recent[training])
                np.testing.assert_array_equal(fitting_y, y_recent[training])
                self.assertFalse(set(fitting_p[:, 0])&set(recent[validation, 0]))
        self.assertEqual(details['oof_rows'], len(recent))
        scores = [row['selection_score'] for row in details['candidates']]
        self.assertEqual(details['selected_index'], int(np.argmax(scores[:11])))
        proper_indices = [index for index, row in enumerate(details['candidates']) if row['kind'] in ['anchor', 'probability']]
        self.assertEqual(details['proper_selected_index'], max(proper_indices, key=lambda index: (details['candidates'][index]['proper_selection_score'], -index)))
        self.assertEqual(scores[0], 0.)
        for model in controls.values():
            prediction = ensemble.predict_model(model, recent)
            self.assertEqual(prediction.shape, (len(recent),))

    def test_invalid_probabilities_fail_instead_of_silent_imputation(self):
        p, y = self.data(42)
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ensemble.fit_simplex(p, y)


if __name__ == '__main__':
    unittest.main()
