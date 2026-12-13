"""Synthetic temporary fixtures test behavior, not model/dataset performance."""

import io
import os
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_risk.cli import main
from review_risk.config import PROJECT_ROOT, load_settings
from review_risk.data import inspect_csv, normalize_text, preprocess_csv, read_csv
from review_risk.runtime import configure_logging, seed_everything


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.processed = self.root / "processed"
        self.raw.mkdir()
        self.source = self.raw / "fixture.csv"
        self.source.write_text("text,label,id\n 不好用 ,0,a\n不好用,1,b\n   ,0,c\n", encoding="utf-8-sig")

    def clean(self, destination):
        return preprocess_csv(self.source, destination, "text", "label", self.raw, self.processed)

    def test_audit_counts_conflicts_and_does_not_write(self):
        original = self.source.read_bytes()
        report = inspect_csv(self.source, "text", "label")
        self.assertEqual((report["rows"], report["empty_text_rows"], report["duplicate_text_rows"],
                          report["conflicting_label_texts"]), (3, 1, 1, 1))
        self.assertEqual(self.source.read_bytes(), original)
        self.assertFalse(self.processed.exists())

    def test_missing_columns_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing column"):
            read_csv(self.source, "absent")

    def test_malformed_csv_rejected(self):
        for content in ("text,text\na,b\n", "text,label\na\n", "text,label\na,b,c\n"):
            with self.subTest(content=content):
                self.source.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_csv(self.source, "text")

    def test_empty_input_has_zero_rows(self):
        self.source.write_text("text,label\n", encoding="utf-8")
        self.assertEqual(inspect_csv(self.source, "text")["rows"], 0)

    def test_normalization_preserves_semantics(self):
        self.assertEqual(normalize_text("  不好用！\n 🙂  "), "不好用！ 🙂")

    def test_preprocess_preserves_source_metadata_and_duplicates(self):
        original = self.source.read_bytes()
        destination = self.processed / "clean.csv"
        self.assertEqual(self.clean(destination)["output_rows"], 2)
        _, rows = read_csv(destination, "text", "label")
        self.assertEqual([row["id"] for row in rows], ["a", "b"])
        self.assertEqual([row["label"] for row in rows], ["0", "1"])
        self.assertEqual(self.source.read_bytes(), original)

    def test_preprocess_refuses_overwrite(self):
        destination = self.processed / "clean.csv"
        self.clean(destination)
        original = destination.read_bytes()
        with self.assertRaises(FileExistsError):
            self.clean(destination)
        self.assertEqual(destination.read_bytes(), original)

    def test_preprocess_protects_raw_and_output_boundary(self):
        for destination in (self.source, self.raw / "new.csv", self.root / "outside.csv"):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                self.clean(destination)

    def config_root(self):
        (self.root / "configs").mkdir()
        (self.root / "configs/default.toml").write_bytes(
            (PROJECT_ROOT / "configs/default.toml").read_bytes())
        return self.root

    def test_config_root_relative_and_environment_precedence(self):
        root = self.config_root()
        (root / ".env").write_text('REVIEW_RISK_SEED=7\nREVIEW_RISK_MODEL_DIR="artifacts"\n', encoding="utf-8")
        with patch.dict(os.environ, {"REVIEW_RISK_SEED": "9"}, clear=True):
            settings = load_settings(root)
        self.assertEqual(settings.seed, 9)
        self.assertEqual(settings.model_dir, (root / "artifacts").resolve())
        self.assertFalse(settings.model_dir.exists())

    def test_invalid_config_fails(self):
        root = self.config_root()
        for env in ({"REVIEW_RISK_SEED": "-1"}, {"REVIEW_RISK_LOG_LEVEL": "invalid"},
                    {"REVIEW_RISK_PROCESSED_DIR": "data/raw/subdir"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    load_settings(root)

    def test_seed_repeatability(self):
        seed_everything(42)
        first = [random.random() for _ in range(5)]
        seed_everything(42)
        self.assertEqual(first, [random.random() for _ in range(5)])

    def test_logging_does_not_duplicate_handlers(self):
        log_file = self.root / "logs" / "test.log"
        configure_logging(log_file=log_file)
        logger = configure_logging(log_file=log_file)
        logger.info("fixture marker")
        self.assertEqual(log_file.read_text(encoding="utf-8").count("fixture marker"), 1)
        configure_logging()  # close the temporary file on Windows
        self.assertFalse(logger.propagate)

    def test_cli_missing_file_returns_failure(self):
        error = io.StringIO()
        with redirect_stderr(error):
            self.assertEqual(main(["check", str(self.root / "absent.csv"), "--text-column", "text"]), 1)
        self.assertIn("ERROR", error.getvalue())

    def test_cli_check_success(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["check", str(self.source), "--text-column", "text"])
        self.assertEqual(status, 0)
        self.assertIn('"rows": 3', output.getvalue())


if __name__ == "__main__":
    unittest.main()
