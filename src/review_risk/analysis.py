"""Join the overall and aspect results for local consumers."""

from .aspects import analyze_aspects
from .data import normalize_text
from .overall import MAX_CHARS


def validate_review(text: str) -> str:
    if len(text) > MAX_CHARS:
        raise ValueError(f"评论最多 {MAX_CHARS} 个字符。")
    text = normalize_text(text)
    if not text:
        raise ValueError("请输入有效评论。")
    return text


def analyze_reviews(predictor, raw_texts):
    texts = [validate_review(text) for text in raw_texts]
    return [
        {"overall": overall, "aspects": analyze_aspects(raw_text)}
        for raw_text, overall in zip(raw_texts, predictor.predict(texts), strict=True)
    ]
