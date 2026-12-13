"""Create original, synthetic Chinese comments for a reproducible smoke experiment."""

import argparse
import csv
from pathlib import Path

# Matched positive/negative sentence pairs. Hold out whole expression families.
OPINIONS = (
    ("这款{item}做工扎实，用着很顺手，推荐购买。", "这款{item}做工粗糙，用着不顺手，不推荐购买。"),
    ("收到{item}很满意，质量很好，买对了。", "收到{item}很失望，质量很差，买错了。"),
    ("这个{item}价格实惠，功能也不错，物有所值。", "这个{item}价格太贵，功能还差，根本不值。"),
    ("试了一个星期，{item}表现稳定，体验比预期好。", "试了一个星期，{item}频繁出故障，体验比预期差。"),
    ("很喜欢这个{item}，用起来舒服，值得回购。", "完全不喜欢这个{item}，用起来难受，不会回购。"),
    ("{item}与描述一致，品质不错，愿意推荐给朋友。", "{item}和描述差别很大，品质太糟，已经申请退货。"),
    ("物流很快，{item}完好无损，服务也很周到。", "物流太慢，{item}到手就坏了，客服也敷衍。"),
    ("{item}用到现在没出过问题，挺可靠的。", "{item}才用了几次就坏了，实在不靠谱。"),
    ("{item}处理得很细致，整体表现让我惊喜。", "{item}有明显瑕疵，整体表现令人失望。"),
    ("虽然等了几天，{item}本身好用，整体满意。", "虽然发货很快，{item}根本不好用，整体失望。"),
    ("本来担心不好用，实际体验不错，{item}值得买。", "本来以为会好用，实际体验糟糕，{item}不值得买。"),
    ("{item}该有的功能都有，操作方便，很满意。", "{item}该有的功能都缺，操作麻烦，很失望。"),
    ("{item}的缺点可以接受，优点更多，个人喜欢。", "{item}的问题无法接受，优点很少，个人后悔购买。"),
    ("{item}一开始看着一般，实际越用越喜欢。", "{item}一开始看着不错，实际越用越后悔。"),
    ("对得起这个价，{item}符合需求，下次还会买。", "对不起这个价，{item}完全达不到要求，下次不会买。"),
    ("{item}没有让我失望，实际使用起来挺满意的。", "{item}一点也不让人省心，使用体验实在糟糕。"),
    ("用了几天，{item}质量过关，买得挺划算。", "用了几天，{item}毛病不断，这笔钱算白花了。"),
    ("从发货到开箱都很顺利，{item}好用，客服答复也及时。", "从发货到开箱都不顺利，{item}难用，客服也不回消息。"),
    ("到手试过了，{item}各方面都合我心意。", "到手试过了，{item}哪里都不合我心意。"),
    ("{item}实用又方便，用完愿意给好评。", "{item}几乎派不上用场，只能给差评。"),
)
ITEMS = ("蓝牙耳机", "移动电源", "平板电脑", "无线鼠标", "电饭煲", "保温杯", "机械键盘", "吹风机")
CONTEXTS = ("", "说说这次购物感受。")
FIELDS = ("review", "label", "cat", "group")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/demo-reviews.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for family, (positive, negative) in enumerate(OPINIONS, start=1):
            for label, pattern in ((1, positive), (0, negative)):
                for item in ITEMS:
                    for context in CONTEXTS:
                        writer.writerow({
                            "review": context + pattern.format(item=item), "label": label,
                            "cat": item, "group": f"expression-{family:02d}",
                        })
    print(f"Created {len(OPINIONS) * len(ITEMS) * len(CONTEXTS) * 2} synthetic rows at {args.output}")


if __name__ == "__main__":
    main()
