import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_ulb_external as ulb


class UlbLauncherTests(unittest.TestCase):
    def folder(self):
        root = ulb.ROOT/'.tmp'
        root.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_custom_official_version3_cache_reused_without_network(self):
        root = self.folder()
        path = root/'datasets'/'mlg-ulb'/'creditcardfraud'/'versions'/'3'/'creditcard.csv'
        path.parent.mkdir(parents=True)
        path.write_text('cached data')
        with patch.dict(os.environ, {'KAGGLEHUB_CACHE': str(root)}), patch.object(ulb, 'ROOT', root/'project'):
            found, origin = ulb.resolve_ulb(download=False)
        self.assertEqual(found, path.resolve())
        self.assertEqual(origin, 'official_kagglehub_version3_cache')

    def test_bad_explicit_path_never_silently_substitutes_other_data(self):
        with self.assertRaises(FileNotFoundError):
            ulb.resolve_ulb(self.folder()/'missing.csv')

    def test_unrelated_or_resampled_file_is_refused(self):
        path = self.folder()/'wrong.csv'
        path.write_text('Time,V1,Amount,Class\n0,0,0,1\n')
        with self.assertRaisesRegex(ValueError, 'schema'):
            ulb.inspect_ulb(path)
        path.write_text(','.join(['Time']+['V'+str(i) for i in range(1,29)]+['Amount','Class'])+'\n'+','.join(['0']*31)+'\n')
        with self.assertRaisesRegex(ValueError, 'raw ULB2013 counts'):
            ulb.inspect_ulb(path)


if __name__ == '__main__':
    unittest.main()
