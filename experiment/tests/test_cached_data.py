import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cached_data import resolve_cached_base
from data_access import SLUG


class CachedDataTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[2]/'.tmp'
        temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.project = self.folder/'project'
        self.project.mkdir()
        self.cache = self.folder/'external Kaggle cache'
        environment = patch.dict(os.environ, {'KAGGLEHUB_CACHE': str(self.cache)})
        environment.start()
        self.addCleanup(environment.stop)

    def make_data(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fraud_bool,month,customer_age\n0,0,30\n1,0,50\n', encoding='utf-8')
        return path

    def test_empty_project_uses_external_kaggle_cache_offline(self):
        expected = self.make_data(self.cache/'datasets'/SLUG/'versions'/'2'/'Base.csv')
        with patch('cached_data.resolve_paths', wraps=__import__('data_access').resolve_paths) as resolver:
            actual = resolve_cached_base({'data_dir': str(self.project/'data')}, self.project)
        self.assertEqual(actual, expected.resolve())
        self.assertFalse(resolver.call_args.kwargs['download'])

    def test_default_home_cache_works_without_cache_environment_override(self):
        fake_home = self.folder/'home'
        expected = self.make_data(fake_home/'.cache'/'kagglehub'/'datasets'/SLUG/'versions'/'2'/'Base.csv')
        with patch.dict(os.environ, {}, clear=True), patch('pathlib.Path.home', return_value=fake_home):
            self.assertEqual(resolve_cached_base({}, self.project), expected.resolve())

    def test_saved_custom_data_directory_is_used(self):
        expected = self.make_data(self.folder/'previous data'/'Base.csv')
        self.assertEqual(resolve_cached_base({'data_dir': str(expected.parent)}, self.project), expected.resolve())

    def test_explicit_file_with_spaces_overrides_other_data(self):
        expected = self.make_data(self.folder/'数据 file'/'original Base.csv')
        self.make_data(self.project/'data'/'Base.csv')
        self.assertEqual(resolve_cached_base({}, self.project, data_file=expected), expected.resolve())

    def test_prior_run_config_custom_path_is_reused(self):
        expected = self.make_data(self.folder/'old external cache'/'Base.csv')
        config = self.project/'results'/'old_run'/'config.json'
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({'inputs': [{'path': str(expected)}]}), encoding='utf-8')
        self.assertEqual(resolve_cached_base({}, self.project), expected.resolve())

    def test_missing_file_has_actionable_error_without_stop_iteration(self):
        with self.assertRaisesRegex(FileNotFoundError, '--data-file'):
            resolve_cached_base({}, self.project)


if __name__ == '__main__':
    unittest.main()
