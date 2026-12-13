"""CSV audit and conservative cleaning. No label inference or dataset download."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path


def normalize_text(text: str) -> str:
    """Keep negations, punctuation, emoji and casing; collapse whitespace only."""
    return re.sub(r"\s+", " ", text).strip()


def read_csv(path: Path, text_column: str, label_column: str | None = None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return parse_csv(stream, (text_column, label_column))


def parse_csv(stream, required_columns=(), max_rows=None):
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames
    if not fields or len(fields) != len(set(fields)) or any(not x for x in fields):
        raise ValueError("CSV must have nonempty, unique column names")
    for column in required_columns:
        if column is not None and column not in fields:
            raise ValueError(f"Missing column: {column}")
    rows = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"CSV field count mismatch at line {reader.line_num}")
        if max_rows is not None and len(rows) == max_rows:
            raise ValueError(f"CSV limit is {max_rows} rows")
        rows.append(row)
    return fields, rows


def inspect_csv(path: Path, text_column: str, label_column: str | None = None):
    fields, rows = read_csv(path, text_column, label_column)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    texts = [normalize_text(row[text_column]) for row in rows]
    counts = Counter(text for text in texts if text)
    labels_by_text = {}
    if label_column:
        for text, row in zip(texts, rows):
            if text:
                labels_by_text.setdefault(text, set()).add(row[label_column].strip())
    return {
        "source": str(path.resolve()),
        "sha256": digest,
        "columns": fields,
        "rows": len(rows),
        "empty_text_rows": texts.count(""),
        "duplicate_text_rows": sum(count - 1 for count in counts.values()),
        "conflicting_label_texts": sum(len(labels) > 1 for labels in labels_by_text.values()),
        "missing_label_rows": sum(not row[label_column].strip() for row in rows) if label_column else None,
        "label_counts": dict(Counter(row[label_column] for row in rows)) if label_column else None,
        "note": "No validation of source/license, product IDs, times or aspect labels performed.",
    }


def preprocess_csv(source: Path, destination: Path, text_column: str,
                   label_column: str | None, raw_dir: Path, processed_dir: Path):
    destination = destination.resolve()
    if destination == source.resolve() or destination.is_relative_to(raw_dir.resolve()):
        raise ValueError("Cannot overwrite source or write into raw data directory")
    if not destination.is_relative_to(processed_dir.resolve()):
        raise ValueError("Output must be within processed_dir")
    fields, rows = read_csv(source, text_column, label_column)
    cleaned = []
    removed_empty = 0
    for row in rows:
        text = normalize_text(row[text_column])
        if not text:
            removed_empty += 1
            continue
        cleaned.append({**row, text_column: text})
    # Keep duplicates/labels/metadata untouched pending a dataset-specific policy.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cleaned)
    return {"input_rows": len(rows), "output_rows": len(cleaned),
            "removed_empty_rows": removed_empty, "output": str(destination),
            "note": "Duplicates retained; no split or label conversion performed."}
