"""Regression tests for group isolation and aspect evidence assignment."""

import csv
import tempfile
import unittest
from pathlib import Path

from review_risk.aspects import analyze_aspects
from review_risk.sentiment_data import prepare


class AspectTests(unittest.TestCase):
    def results(self, text):
        return {row["aspect"]: row["polarity"] for row in analyze_aspects(text)}

    def test_conflicting_clauses_have_independent_polarity(self):
        self.assertEqual(
            self.results("做工扎实，但是物流很慢，包装很严实。"),
            {"产品质量": "正向", "物流": "负向", "包装配件": "正向"},
        )

    def test_aspect_without_opinion_and_explicit_neutral(self):
        self.assertEqual(
            self.results("收到快递了。包装中规中矩。"),
            {"物流": "无法判断", "包装配件": "中性"},
        )

    def test_negation_and_mixed_sentiments(self):
        self.assertEqual(
            self.results("音质不清晰。不过续航很稳定。"),
            {"功能性能": "正负并存"},
        )
        self.assertEqual(self.results("以后再来补评。"), {})


class PreparationTests(unittest.TestCase):
    def test_invalid_duplicates_and_group_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "reviews.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["review", "label", "group"])
                for i in range(20):
                    writer.writerows([(f"总体好 {i}", 1, i), (f"总体差 {i}", 0, i)])
                writer.writerows([("  总体好    1 ", 1, 1), ("同一条", 0, 2),
                                  ("同一条", 1, 3), (" ", 1, 2), ("异常标签", 2, 2)])
            result = prepare(source, root / "splits", seed=42)
            self.assertEqual(result["duplicates_removed"], 1)
            self.assertEqual(result["conflicting_rows_removed"], 2)
            self.assertEqual(result["invalid_rows"], 2)
            seen = set()
            for split in result["splits"].values():
                groups = set(split["groups"])
                self.assertFalse(seen & groups)
                seen |= groups
            self.assertEqual(len(seen), 20)


if __name__ == "__main__":
    unittest.main()
