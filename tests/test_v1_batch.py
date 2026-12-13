"""Check CSV compatibility, row failures and spreadsheet-safe export."""

import csv
import io
import unittest

from review_risk.batch import MAX_ROWS, analyze_batch, csv_output, read_reviews


class BatchTests(unittest.TestCase):
    def test_utf8_bom_and_quoted_multiline_review(self):
        payload = '评论,编号\r\n"物流很慢\n包装完好",1\r\n'.encode("utf-8-sig")
        self.assertEqual(read_reviews(payload), ["物流很慢\n包装完好"])

    def test_rejects_invalid_batch_structure(self):
        for payload in (b"other\nhello\n", b"review\na,b\n", b"review\n", b"review\n\xff",
                        b"review\n" + b"sample\n" * (MAX_ROWS + 1)):
            with self.subTest(payload_size=len(payload)), self.assertRaises(ValueError):
                read_reviews(payload)

    def test_all_invalid_rows_are_reported_without_loading_model(self):
        def should_not_load():
            self.fail("A model was loaded for an all-invalid batch")

        rows = analyze_batch([" ", "长" * 2001], should_not_load)
        self.assertEqual([row["评论序号"] for row in rows], [1, 2])
        self.assertIn("有效评论", rows[0]["处理状态"])
        self.assertIn("2000", rows[1]["处理状态"])

    def test_formula_like_review_escaped_in_csv(self):
        output = csv_output([{"评论序号": 1, "评论": "  =3+3", "处理状态": "已分析",
                              "方面结果": [{"aspect": "物流", "polarity": "负向"}]}])
        row = next(csv.DictReader(io.StringIO(output.decode("utf-8-sig"))))
        self.assertEqual(row["评论"], "'  =3+3")
        self.assertIn("物流", row["方面结果"])


if __name__ == "__main__":
    unittest.main()
