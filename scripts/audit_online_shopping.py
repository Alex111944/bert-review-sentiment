"""Audit the locally authorized original ZIP; no downloading or training."""
import csv
import hashlib
import io
import json
import math
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / 'data/raw/online_shopping_10_cats'
    archive = folder / 'online_shopping_10_cats.zip'
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as package:
        members = package.infolist()
        candidates = [item for item in members if Path(item.filename).name == 'online_shopping_10_cats.csv' and not item.is_dir()]
        if len(candidates) != 1:
            raise ValueError('Expected exactly one dataset CSV')
        member = candidates[0]
        if member.file_size > 100_000_000:
            raise ValueError('CSV exceeds audit size limit')
        content = package.read(member)  # ZIP CRC is verified by zipfile
    target = folder / 'online_shopping_10_cats.csv'
    if target.exists():
        if target.read_bytes() != content:
            raise ValueError('Existing raw CSV differs; refusing overwrite')
    else:
        with target.open('xb') as stream:
            stream.write(content)
    decoded = content.decode('utf-8-sig', errors='strict')
    reader = csv.DictReader(io.StringIO(decoded, newline=''), strict=True)
    if reader.fieldnames != ['cat', 'label', 'review']:
        raise ValueError(f'Unexpected columns: {reader.fieldnames}')
    rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed field count')
    normalized = lambda text: re.sub(r'\s+', ' ', text).strip()
    texts = [row['review'] for row in rows]
    clean_texts = [normalized(text) for text in texts]
    groups = defaultdict(list)
    for i, text in enumerate(clean_texts):
        groups[text].append(i)
    nonempty = {text: indexes for text, indexes in groups.items() if text}
    conflict = {text for text, indexes in nonempty.items() if len({rows[i]['label'] for i in indexes}) > 1}
    crosscat = {text for text, indexes in nonempty.items() if len({rows[i]['cat'] for i in indexes}) > 1}

    def duplicate_summary(values):
        counts = Counter(values)
        return {'groups': sum(n > 1 for n in counts.values()), 'extra_rows': sum(n - 1 for n in counts.values())}

    lengths = sorted(map(len, texts))
    def percentile(p):
        return lengths[max(0, math.ceil(len(lengths)*p)-1)]
    eligible = set()
    for row, text in zip(rows, clean_texts):
        if text and text not in conflict and row['label'] in {'0','1'} and row['cat'].strip():
            eligible.add((row['cat'], row['label'], text))
    result = {
        'zip_sha256': before, 'zip_bytes': archive.stat().st_size,
        'members': [{'name': item.filename, 'bytes': item.file_size} for item in members],
        'csv_bytes': len(content), 'csv_sha256': hashlib.sha256(content).hexdigest(),
        'encoding': 'UTF-8 with BOM' if content.startswith(b'\xef\xbb\xbf') else 'UTF-8 (strict decoding passed; no BOM)',
        'columns': reader.fieldnames, 'rows': len(rows),
        'labels': dict(Counter(row['label'] for row in rows)),
        'categories': dict(Counter(row['cat'] for row in rows)),
        'category_labels': {cat: dict(Counter(row['label'] for row in rows if row['cat'] == cat)) for cat in sorted({row['cat'] for row in rows})},
        'empty_exact': texts.count(''), 'empty_after_whitespace': clean_texts.count(''),
        'missing_category_rows': sum(not row['cat'].strip() for row in rows),
        'invalid_label_rows': sum(row['label'] not in {'0','1'} for row in rows),
        'full_row_duplicates': duplicate_summary(tuple(row[field] for field in reader.fieldnames) for row in rows),
        'raw_text_duplicates_nonempty': duplicate_summary(text for text in texts if text),
        'normalized_text_duplicates_nonempty': duplicate_summary(text for text in clean_texts if text),
        'normalized_conflict_groups': len(conflict),
        'normalized_conflict_rows': sum(len(nonempty[text]) for text in conflict),
        'raw_conflict_groups': sum(len({row['label'] for row in rows if row['review'] == text}) > 1 for text, n in Counter(texts).items() if text and n > 1),
        'normalized_cross_category_groups': len(crosscat),
        'length_chars_raw': {'min': min(lengths), 'max': max(lengths), 'mean': statistics.mean(lengths), 'median': statistics.median(lengths), 'p90': percentile(.9), 'p95': percentile(.95), 'p99': percentile(.99)},
        'candidate_after_filter_and_normalized_full_row_dedup': len(eligible),
        'candidate_label_counts': dict(Counter(label for cat,label,text in eligible)),
        'candidate_text_groups': len({text for cat,label,text in eligible}),
        'note': 'Candidate counts only; no cleaning or split outputs written; percentiles use nearest rank; lengths are characters, not tokens.'
    }
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == before
    assert sum(result['labels'].values()) == sum(result['categories'].values()) == len(rows)
    output = ROOT / 'logs/online_shopping_audit.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
