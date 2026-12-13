"""Validate uploaded CSVs, run shared inference and export the row results."""

import csv
import io
import json

from .analysis import analyze_reviews, validate_review
from .data import parse_csv

MAX_ROWS = 500
MAX_BYTES = 2 * 1024 * 1024
COLUMNS = ("评论序号", "评论", "处理状态", "总体情感", "正向分数", "负向分数", "总体文本截断", "方面结果")


def read_reviews(data: bytes) -> list[str]:
    if len(data) > MAX_BYTES:
        raise ValueError("CSV 最大为 2 MB。")
    try:
        fields, rows = parse_csv(io.StringIO(data.decode("utf-8-sig"), newline=""), max_rows=MAX_ROWS)
    except UnicodeError as error:
        raise ValueError("请将 CSV 保存为 UTF-8 或 UTF-8 BOM 编码。") from error
    except (csv.Error, ValueError) as error:
        raise ValueError(f"CSV 格式无效（最多 {MAX_ROWS} 条，列名必须唯一且每行列数相同）。{error}") from error
    column = next((name for name in ("review", "评论") if name in fields), None)
    if column is None:
        raise ValueError("CSV 需要 review 或 评论 列。")
    if not rows:
        raise ValueError("CSV 中没有评论数据。")
    return [row[column] for row in rows]


def analyze_batch(texts, load_predictor):
    rows, valid_indices = [], []
    for index, text in enumerate(texts, start=1):
        row = {"评论序号": index, "评论": text, "处理状态": "已分析"}
        try:
            validate_review(text)
        except ValueError as error:
            row["处理状态"] = str(error)
        else:
            valid_indices.append(index - 1)
        rows.append(row)
    if not valid_indices:
        return rows
    results = analyze_reviews(load_predictor(), [texts[index] for index in valid_indices])
    for index, result in zip(valid_indices, results, strict=True):
        overall = result["overall"]
        rows[index].update({
            "总体情感": overall["label"], "正向分数": overall["probabilities"]["正向"],
            "负向分数": overall["probabilities"]["负向"], "总体文本截断": overall["truncated"],
            "方面结果": result["aspects"],
        })
    return rows


def csv_output(rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    for row in rows:
        exported = row.copy()
        review = exported["评论"]
        if review.lstrip().startswith(("=", "+", "-", "@")) or review.startswith(("\t", "\r", "\n")):
            exported["评论"] = "'" + review
        if "方面结果" in exported:
            exported["方面结果"] = json.dumps(exported["方面结果"], ensure_ascii=False)
        writer.writerow(exported)
    return stream.getvalue().encode("utf-8-sig")
