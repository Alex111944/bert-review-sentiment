"""Integration check of audit counts using temporary synthetic CSV only."""
import importlib.util
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


class DatasetAuditTests(unittest.TestCase):
    def test_conflicts_empty_and_repeat_preserve_raw(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/audit_online_shopping.py'
        spec = importlib.util.spec_from_file_location('dataset_audit', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'data/raw/online_shopping_10_cats'
            folder.mkdir(parents=True)
            archive = folder / 'online_shopping_10_cats.zip'
            with zipfile.ZipFile(archive, 'w') as package:
                package.writestr('online_shopping_10_cats.csv', 'cat,label,review\na,0,same\nb,1,same\na,1,\na,1,good\n')
            before = archive.read_bytes()
            with patch.object(module, 'ROOT', root), redirect_stdout(StringIO()):
                module.main()
                csv_before = (folder / 'online_shopping_10_cats.csv').read_bytes()
                module.main()
            result = json.loads((root / 'logs/online_shopping_audit.json').read_text(encoding='utf-8'))
            self.assertEqual(result['rows'], 4)
            self.assertEqual(result['normalized_conflict_groups'], 1)
            self.assertEqual(result['normalized_conflict_rows'], 2)
            self.assertEqual(result['empty_exact'], 1)
            self.assertEqual(result['candidate_after_filter_and_normalized_full_row_dedup'], 1)
            self.assertEqual(archive.read_bytes(), before)
            self.assertEqual((folder / 'online_shopping_10_cats.csv').read_bytes(), csv_before)
