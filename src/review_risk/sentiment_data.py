"""Build a fixed, group-disjoint dataset for binary sentiment experiments."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .data import normalize_text, read_csv

SPLITS = ("train", "validation", "test")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source: Path, destination: Path, seed: int) -> dict:
    fields, rows = read_csv(source, "review", "label")
    observed = {}
    for line, row in enumerate(rows, start=2):
        text = normalize_text(row["review"])
        if not text or row["label"].strip() not in ("0", "1"):
            continue
        observed.setdefault(text, []).append({
            "review": text, "label": int(row["label"]), "cat": row.get("cat", "").strip(),
            "group": row.get("group", "").strip(), "source_row": line,
        })

    clean = []
    groups_by_text = {}
    duplicates = conflicts = 0
    for text, versions in observed.items():
        if len({row["label"] for row in versions}) != 1:
            conflicts += len(versions)
            continue
        duplicates += len(versions) - 1
        clean.append(versions[0])
        groups_by_text[text] = {row["group"] for row in versions if row["group"]}

    indices = np.arange(len(clean))
    labels = [row["label"] for row in clean]
    if set(labels) != {0, 1}:
        raise ValueError("Training data needs both labels (0 and 1)")
    if "group" in fields:
        # Fail closed if alternatives could connect nominally separate groups.
        if any(len(groups) != 1 for groups in groups_by_text.values()) or any(
            not row["group"] for row in clean
        ):
            raise ValueError("Each retained review must have exactly one nonempty group")
        groups = np.array([row["group"] for row in clean])
        train, holdout = next(GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=seed
        ).split(indices, labels, groups))
        validation, test = next(GroupShuffleSplit(
            n_splits=1, test_size=0.5, random_state=seed
        ).split(holdout, groups=groups[holdout]))
        parts = (train, holdout[validation], holdout[test])
    else:
        train, holdout = train_test_split(indices, test_size=0.2, random_state=seed, stratify=labels)
        validation, test = train_test_split(
            holdout, test_size=0.5, random_state=seed, stratify=np.asarray(labels)[holdout]
        )
        parts = (train, validation, test)

    if any({labels[i] for i in selection} != {0, 1} for selection in parts):
        raise ValueError("Every split needs both labels; review input labels and grouping")

    destination.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for split, selection in zip(SPLITS, parts, strict=True):
        subset = [clean[i] for i in sorted(selection)]
        path = destination / f"{split}.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(clean[0]))
            writer.writeheader()
            writer.writerows(subset)
        manifest[split] = {
            "rows": len(subset), "labels": dict(Counter(row["label"] for row in subset)),
            "groups": sorted({row["group"] for row in subset} - {""}), "sha256": sha256(path),
        }
    return {
        "source_sha256": sha256(source), "seed": seed, "input_rows": len(rows),
        "invalid_rows": len(rows) - sum(map(len, observed.values())),
        "duplicates_removed": duplicates, "conflicting_rows_removed": conflicts,
        "splits": manifest,
    }
