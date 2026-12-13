"""Local Chinese BERT sentiment inference and shared tokenizer limits."""

from pathlib import Path
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_CHARS = 2000
LABELS = ("负向", "正向")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = PROJECT_ROOT / "outputs" / "v1-demo"


def select_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请检查 PyTorch 环境或使用 --device cpu。")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def token_batches(tokenizer, texts, max_length):
    return tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")


class OverallPredictor:
    def __init__(self, run_dir: Path, device: str = "auto"):
        if not (run_dir / "metrics.json").is_file():
            raise FileNotFoundError(f"找不到已完成的训练输出：{run_dir.name}")
        self.metadata = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        self.max_length = self.metadata["settings"]["max_length"]
        checkpoint = run_dir / "checkpoint"
        self.device = select_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()

    @torch.inference_mode()
    def predict(self, texts):
        rows = []
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            untruncated = self.tokenizer(list(batch), verbose=False)["input_ids"]
            tokens = token_batches(self.tokenizer, batch, self.max_length).to(self.device)
            scores = self.model(**tokens).logits.float().softmax(dim=1).cpu().tolist()
            rows.extend({
                "label": LABELS[max(range(len(values)), key=values.__getitem__)],
                "probabilities": dict(zip(LABELS, values, strict=True)),
                "truncated": len(raw) > self.max_length,
            } for raw, values in zip(untruncated, scores, strict=True))
        return rows
