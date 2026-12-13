"""Fine-tune and evaluate a binary Chinese BERT model on a fixed split."""

import argparse
import json
import time
from pathlib import Path

import torch
import transformers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import read_csv
from .overall import LABELS, select_device, token_batches
from .runtime import seed_everything
from .sentiment_data import SPLITS, prepare, sha256


def load_rows(path):
    return read_csv(path, "review", "label")[1]


def evaluate_scores(truth, predictions):
    return {
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=[0, 1], average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            truth, predictions, labels=[0, 1], target_names=LABELS, output_dict=True, zero_division=0,
        ),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    truth, predictions = [], []
    for tokens, labels in loader:
        logits = model(**tokens.to(device)).logits
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        truth.extend(labels.tolist())
    return evaluate_scores(truth, predictions)


def train(args):
    started = time.perf_counter()
    device = select_device(args.device)
    seed_everything(args.seed, include_ml=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif torch.get_num_threads() > 8:
        torch.set_num_threads(8)

    splits = args.run_dir / "splits"
    manifest = prepare(args.input, splits, args.seed)
    (args.run_dir / "split-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    train_rows, val_rows, test_rows = (load_rows(splits / f"{name}.csv") for name in SPLITS)
    print(f"device={device}, splits={list(map(len, (train_rows, val_rows, test_rows)))}", flush=True)

    revision = args.revision
    download_manifest = Path(args.base_model) / "source.json"
    if download_manifest.is_file():
        revision = json.loads(download_manifest.read_text(encoding="utf-8"))["revision"]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, revision=revision, num_labels=2, use_safetensors=True,
        id2label=dict(enumerate(LABELS)), label2id={name: idx for idx, name in enumerate(LABELS)},
    ).to(device)

    def collate(rows):
        tokens = token_batches(tokenizer, [row["review"] for row in rows], args.max_length)
        return tokens, torch.tensor([int(row["label"]) for row in rows])

    loader_args = dict(batch_size=args.batch_size, collate_fn=collate)
    train_loader = DataLoader(train_rows, shuffle=True, **loader_args)
    val_loader = DataLoader(val_rows, **loader_args)
    test_loader = DataLoader(test_rows, **loader_args)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_f1, best_epoch = -1.0, 0
    history = []
    checkpoint = args.run_dir / "checkpoint"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for tokens, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**tokens.to(device), labels=labels.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.detach() * labels.size(0)
        validation = evaluate(model, val_loader, device)
        entry = {
            "epoch": epoch, "train_loss": total_loss.item() / len(train_rows),
            "validation_accuracy": validation["accuracy"], "validation_macro_f1": validation["macro_f1"],
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1, best_epoch = validation["macro_f1"], epoch
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)

    del optimizer, model
    best_model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).to(device)
    test_metrics = evaluate(best_model, test_loader, device)
    del best_model

    baseline = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3)),
        LogisticRegression(max_iter=500, random_state=args.seed),
    )
    baseline.fit([row["review"] for row in train_rows], [int(row["label"]) for row in train_rows])
    baseline_metrics = evaluate_scores(
        [int(row["label"]) for row in test_rows], baseline.predict([row["review"] for row in test_rows])
    )
    metadata = {
        "dataset_note": args.dataset_note, "split_manifest": manifest,
        "settings": {
            "base_model": args.base_model if not download_manifest.is_file()
            else json.loads(download_manifest.read_text(encoding="utf-8"))["url"],
            "revision": revision, "epochs": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "max_length": args.max_length, "seed": args.seed,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "precision": "BF16 mixed precision" if use_bf16 else "FP32",
            "torch": torch.__version__, "transformers": transformers.__version__,
        },
        "validation_history": history, "best_epoch": best_epoch, "test": test_metrics,
        "baseline_test": baseline_metrics, "label_order": list(LABELS),
        "weight_sha256": sha256(checkpoint / "model.safetensors"),
        "seconds": round(time.perf_counter() - started, 2),
        "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda" else None,
    }
    metrics_tmp = args.run_dir / "metrics.json.tmp"
    metrics_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics_tmp.replace(args.run_dir / "metrics.json")
    print(json.dumps({"test": test_metrics, "baseline_test": baseline_metrics}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-note", required=True)
    parser.add_argument("--base-model", default="google-bert/bert-base-chinese")
    parser.add_argument("--revision", default="8f23c25b06e129b6c986331a13d8d025a92cf0ea")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not 8 <= args.max_length <= 512 or min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("Expected max_length in [8, 512] and positive epochs, batch size and learning rate")
    train(args)


if __name__ == "__main__":
    main()
