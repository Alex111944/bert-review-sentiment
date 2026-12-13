"""Explainable aspect-category and polarity prototype for Chinese reviews."""

import re
from collections import defaultdict

KEYWORDS = {
    "产品质量": ("产品质量", "质量", "品质", "做工", "材质", "耐用", "瑕疵", "掉漆", "坏了", "破损"),
    "功能性能": ("续航", "电池", "音质", "降噪", "拍照", "性能", "功能", "屏幕", "充电",
                 "信号", "操作", "速度", "发热", "卡顿", "好用", "难用"),
    "包装配件": ("包装", "外盒", "纸盒", "配件", "赠品", "说明书", "封条"),
    "价格性价比": ("性价比", "价格", "价钱", "售价", "优惠", "划算", "物有所值", "太贵"),
    "物流": ("快递", "物流", "配送", "发货", "到货", "送货", "运费"),
    "售后": ("客服", "售后", "退货", "换货", "退款", "保修", "维修"),
}
TERMS = {
    "正向": ("不算贵", "没有问题", "不敷衍", "满意", "不错", "很好", "挺好", "好用", "顺手", "稳定",
             "流畅", "扎实", "结实", "耐用", "清晰", "很快", "及时", "周到", "专业", "实惠",
             "划算", "物有所值", "值这个价", "精致", "严实", "完好", "贴心", "给力", "靠谱", "安静",
             "合适", "便宜", "丰富", "方便", "出色", "灵敏", "热情", "快", "好"),
    "负向": ("不满意", "不划算", "不顺手", "不值", "不好用", "不好", "很差", "太差", "粗糙", "差劲",
             "失望", "敷衍", "糟糕", "不回消息", "不回复", "没回复", "破损", "掉漆",
             "坏了", "瑕疵", "故障", "卡顿", "太贵", "太慢", "很慢", "漏发", "少了", "发热严重",
             "闷", "难用", "松散", "拖延", "迟到", "损坏", "延误", "漏水", "缺件", "太短",
             "断连", "跳格", "杂音", "贵", "慢", "差"),
    "中性": ("一般般", "普普通通", "中规中矩", "还行", "一般", "正常", "尚可"),
}
POLARITIES = ("正向", "负向", "中性", "正负并存", "无法判断")
BOUNDARIES = re.compile(r"[。；;！？!?\n，,、]+|但是|(?<!不)但|不过(?!关)|然而|而且")
NEGATION = re.compile(r"(?:不太|并不|不是很|不够|不怎么|没有|没|不)(?:很|太|那么|够)?$")
SENTIMENT_LOOKUP = {word: polarity for polarity, words in TERMS.items() for word in words}
SENTIMENT_PATTERN = re.compile("|".join(map(re.escape, sorted(SENTIMENT_LOOKUP, key=len, reverse=True))))
ASPECT_LOOKUP = {word: aspect for aspect, words in KEYWORDS.items() for word in words}
ASPECT_PATTERN = re.compile("|".join(map(re.escape, sorted(ASPECT_LOOKUP, key=len, reverse=True))))


def distance(left, right):
    return max(left.start() - right.end(), right.start() - left.end(), 0)


def analyze_aspects(text: str) -> list[dict]:
    findings = defaultdict(list)
    for clause in BOUNDARIES.split(text):
        clause = clause.strip()
        anchors = list(ASPECT_PATTERN.finditer(clause))
        if not anchors:
            continue
        scores = defaultdict(set)
        for term in SENTIMENT_PATTERN.finditer(clause):
            anchor = min(anchors, key=lambda match: distance(match, term))
            embedded = anchor.start() <= term.start() and term.end() <= anchor.end()
            if distance(anchor, term) > 12 or (embedded and term.span() != anchor.span()):
                continue
            label = SENTIMENT_LOOKUP[term.group()]
            if label in ("正向", "负向") and NEGATION.search(clause[:term.start()]):
                label = "负向" if label == "正向" else "正向"
            scores[ASPECT_LOOKUP[anchor.group()]].add(label)
        for aspect in dict.fromkeys(ASPECT_LOOKUP[anchor.group()] for anchor in anchors):
            findings[aspect].append((clause, scores[aspect]))

    results = []
    for aspect, entries in findings.items():
        votes = set().union(*(votes for _, votes in entries))
        if {"正向", "负向"} <= votes:
            polarity = "正负并存"
        else:
            polarity = next((name for name in POLARITIES if name in votes), "无法判断")
        results.append({
            "aspect": aspect, "polarity": polarity,
            "evidence": list(dict.fromkeys(clause for clause, _ in entries)),
        })
    return results
