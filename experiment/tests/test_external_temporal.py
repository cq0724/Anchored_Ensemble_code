import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from external_temporal import prepare_data


class ExternalTemporalTests(unittest.TestCase):
    def folder(self):
        root = Path(__file__).resolve().parents[2]/'.tmp'
        root.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_chronology_no_identifier_or_demographic_fabrication(self):
        path = self.folder()/'external.csv'
        raw = pd.DataFrame(dict(ID=np.arange(160)[::-1], time=np.arange(160)[::-1],
                                label=np.arange(160)%2, feature=np.arange(160)*.3))
        raw.to_csv(path, index=False)
        prepared, mapping, metadata = prepare_data(path, 'label', 'time', 'numeric', 8, ['ID'])
        self.assertEqual(set(prepared), {'feature', 'month', 'fraud_bool'})
        self.assertNotIn('customer_age', prepared)
        self.assertTrue(np.all(np.diff(mapping.relative_time) >= 0))
        self.assertEqual(prepared.month.nunique(), 8)
        self.assertEqual(metadata['delay_unit'], 'time-quantile period, not necessarily a month')

    def test_future_label_changes_cannot_change_time_partitions(self):
        path = self.folder()/'external.csv'
        raw = pd.DataFrame(dict(time=np.repeat(np.arange(80), 2), label=np.arange(160)%2, feature=np.arange(160)))
        raw.to_csv(path, index=False)
        first, mapping, _ = prepare_data(path, 'label', 'time', 'numeric', 8, [])
        raw.loc[raw.time >= 60, 'label'] = 1-raw.loc[raw.time >= 60, 'label']
        raw.to_csv(path, index=False)
        second, changed_mapping, _ = prepare_data(path, 'label', 'time', 'numeric', 8, [])
        np.testing.assert_array_equal(first.month, second.month)
        pd.testing.assert_frame_equal(mapping, changed_mapping)
        self.assertTrue((mapping.groupby('relative_time').period.nunique() == 1).all())

    def test_invalid_target_and_missing_time_fail_explicitly(self):
        path = self.folder()/'bad.csv'
        raw = pd.DataFrame(dict(time=np.arange(160, dtype=float), label=np.arange(160)%2, feature=1))
        raw.loc[0, 'time'] = np.nan
        raw.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            prepare_data(path, 'label', 'time', 'numeric', 8, [])
        raw.time = np.arange(160)
        raw.loc[0, 'label'] = 3
        raw.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            prepare_data(path, 'label', 'time', 'numeric', 8, [])

    def test_exact_dedup_keeps_original_source_row_identifiers(self):
        path = self.folder()/'duplicates.csv'
        raw = pd.DataFrame(dict(time=np.arange(160), label=np.arange(160)%2, feature=np.arange(160)))
        raw = pd.concat([raw.iloc[:40], raw.iloc[[4]], raw.iloc[40:]], ignore_index=True)
        raw.to_csv(path, index=False)
        frame, mapping, metadata = prepare_data(path, 'label', 'time', 'numeric', 8, [], True)
        self.assertEqual(len(frame), 160)
        self.assertEqual(metadata['exact_duplicates_removed'], 1)
        self.assertNotIn(40, set(mapping.source_row))
        self.assertEqual(mapping.source_row.max(), 160)
        np.testing.assert_array_equal(raw.iloc[mapping.source_row].time, mapping.relative_time)


if __name__ == '__main__':
    unittest.main()
