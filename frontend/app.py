"""Streamlit V1.0 interface for local review analysis."""

import hashlib
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from review_risk.analysis import analyze_reviews, validate_review
from review_risk.aspects import KEYWORDS, POLARITIES
from review_risk.batch import COLUMNS, analyze_batch, csv_output, read_reviews
from review_risk.overall import DEFAULT_RUN, LABELS, MAX_CHARS, OverallPredictor

COLORS = {"正向": "#138372", "负向": "#CE614E", "中性": "#68808F",
          "正负并存": "#9A6B21", "无法判断": "#A1ABA7"}
RUN_DIR = Path(os.getenv("REVIEW_SENTIMENT_RUN", str(DEFAULT_RUN))).resolve()
STYLE = """
<style>
.block-container { max-width: 1240px; padding-top: 3rem; padding-bottom: 2rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stVerticalBlockBorderWrapper"] > div { background: white; border-color: #DCE8E3; }
h1 { font-size: clamp(1.75rem, 4vw, 2.8rem) !important; letter-spacing: -.035em; }
h2, h3 { letter-spacing: -.022em; }
div[data-testid="stMetricValue"] { font-weight: 720; letter-spacing: -.03em; }
[data-testid="stCaptionContainer"] { color: #4C6860; }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_predictor(run_dir: Path, weight_mtime: int, device: str):
    return OverallPredictor(run_dir, device)


def predictor_for_run():
    metrics = RUN_DIR / "metrics.json"
    if not metrics.is_file():
        raise FileNotFoundError(f"缺少已完成的训练目录 {RUN_DIR.name}，请先按 README 完成训练。")
    return load_predictor(RUN_DIR, metrics.stat().st_mtime_ns, os.getenv("REVIEW_SENTIMENT_DEVICE", "auto"))


def score_chart(values, x_title, maximum=None):
    labels = list(values)
    figure = go.Figure(go.Bar(
        x=list(values.values()), y=labels, orientation="h",
        marker_color=[COLORS[name] for name in labels],
        hovertemplate="%{y} · %{x}<extra></extra>",
    ))
    figure.update_layout(
        height=152 if len(labels) == 2 else 215, margin=dict(l=0, r=12, t=4, b=36),
        showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#27413B"), xaxis_title=x_title, yaxis_autorange="reversed",
    )
    figure.update_xaxes(range=[0, maximum] if maximum else None, gridcolor="#E4ECE8",
                        tickformat=".0%" if maximum == 1 else None, rangemode="tozero")
    return figure


def show_result(result):
    overall = result["overall"]
    with st.container(border=True):
        st.markdown("### 总体情感")
        label = overall["label"]
        label_col, score_col = st.columns(2)
        label_col.metric("BERT 分类", label)
        score_col.metric("对应 Softmax 分数", f"{overall['probabilities'][label]:.1%}")
        st.plotly_chart(score_chart(
            {name: overall["probabilities"][name] for name in reversed(LABELS)}, "模型分数", 1
        ), use_container_width=True, config={"displayModeBar": False}, key="single-overall")
        if overall["truncated"]:
            st.warning("总体分类只读取模型长度上限内的文本，方面规则读取整条评论。")

    with st.container(border=True):
        st.markdown("### 方面与情感")
        st.caption("规则原型 · 按子句和关键词定位观点")
        if not result["aspects"]:
            st.info("没有匹配到已配置的评价方面。")
            return
        table = [
            {"方面": row["aspect"], "情感": row["polarity"], "评论片段": " / ".join(row["evidence"])}
            for row in result["aspects"]
        ]
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        counts = {label: sum(row["情感"] == label for row in table) for label in POLARITIES}
        st.plotly_chart(
            score_chart({name: count for name, count in counts.items() if count}, "方面数"),
            use_container_width=True, config={"displayModeBar": False}, key="single-aspects",
        )


EXAMPLES = {
    "多方面评价": "耳机音质清晰，做工扎实，包装很严实，但是物流很慢，客服回复敷衍。",
    "正向评价": "质量很好，包装完好，物流很快，这次购物很满意。",
    "负向评价": "功能很差，充电不稳定，价格太贵，客服一直不回复。",
}


def load_example():
    choice = st.session_state.example_name
    if choice:
        st.session_state.review_text = EXAMPLES[choice]
        st.session_state.pop("single_result", None)


def single_review():
    entry, results = st.columns([0.88, 1.12], gap="large")
    with entry:
        with st.container(border=True):
            st.markdown("### 输入评论")
            st.selectbox(
                "填入示例", list(EXAMPLES), index=None, placeholder="选择一条示例评论",
                key="example_name", on_change=load_example,
            )
            with st.form("single-review", border=False):
                review = st.text_area(
                    "中文商品评论", height=145, placeholder="粘贴或输入一条商品评论…",
                    max_chars=MAX_CHARS, key="review_text",
                )
                submitted = st.form_submit_button("分析评论", type="primary", use_container_width=True)
            if submitted:
                st.session_state.pop("single_result", None)
                try:
                    validate_review(review)
                    with st.spinner("正在分析…"):
                        st.session_state.single_result = analyze_reviews(predictor_for_run(), [review])[0]
                except (ValueError, OSError, RuntimeError) as error:
                    st.error(str(error))
    with results:
        if "single_result" in st.session_state:
            show_result(st.session_state.single_result)
        else:
            with st.container(border=True):
                st.markdown("### 分析结果")
                st.caption("提交评论后查看总体情感、各评价方面和对应文本片段。")


def batch_charts(rows):
    successful = [row for row in rows if row["处理状态"] == "已分析"]
    if not successful:
        return
    overall, aspect = st.columns([0.88, 1.12], gap="large")
    with overall:
        with st.container(border=True):
            st.markdown("### 总体情感分布")
            counts = {label: sum(row["总体情感"] == label for row in successful) for label in reversed(LABELS)}
            st.plotly_chart(score_chart(counts, "评论数"), use_container_width=True,
                            config={"displayModeBar": False}, key="batch-overall")
    with aspect:
        with st.container(border=True):
            st.markdown("### 各方面情感分布")
            findings = [found for row in successful for found in row["方面结果"]]
            matched = [name for name in KEYWORDS if any(row["aspect"] == name for row in findings)]
            if not matched:
                st.caption("本批次没有匹配到已配置的评价方面。")
                return
            figure = go.Figure()
            for polarity in POLARITIES:
                counts = [sum(row["aspect"] == name and row["polarity"] == polarity for row in findings)
                          for name in matched]
                if any(counts):
                    figure.add_bar(name=polarity, x=counts, y=matched, orientation="h",
                                   marker_color=COLORS[polarity])
            figure.update_layout(
                barmode="stack", height=265, margin=dict(l=0, r=12, t=6, b=42),
                yaxis_autorange="reversed", xaxis_title="命中评论数",
                legend=dict(orientation="h", y=1.13),
            )
            st.plotly_chart(figure, use_container_width=True,
                            config={"displayModeBar": False}, key="batch-aspects")


def batch_review():
    with st.container(border=True):
        upload = st.file_uploader(
            "上传 UTF-8 CSV", type=["csv"], help="包含 review 或 评论 列，最多 500 条、2 MB。",
        )
        if upload is None:
            st.session_state.pop("batch_result", None)
            return
        payload = upload.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        if st.session_state.get("batch_result", (None,))[0] != digest:
            st.session_state.pop("batch_result", None)
        if st.button("分析 CSV", type="primary", key="analyze_batch"):
            st.session_state.pop("batch_result", None)
            try:
                with st.spinner("正在分析批量评论…"):
                    rows = analyze_batch(read_reviews(payload), predictor_for_run)
                st.session_state.batch_result = (digest, rows)
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))
        if "batch_result" not in st.session_state:
            return
    rows = st.session_state.batch_result[1]
    good = sum(row["处理状态"] == "已分析" for row in rows)
    total, analyzed, skipped = st.columns(3)
    total.metric("CSV 评论数", len(rows))
    analyzed.metric("已分析", good)
    skipped.metric("待修正", len(rows) - good)
    batch_charts(rows)
    with st.container(border=True):
        st.markdown("### 评论明细")
        table = pd.DataFrame([
            {
                **row,
                "方面结果": " / ".join(f"{item['aspect']} · {item['polarity']}" for item in row.get("方面结果", [])),
            } for row in rows
        ], columns=COLUMNS)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("下载分析结果", csv_output(rows), "评论情感分析结果.csv", "text/csv")


def main():
    st.set_page_config(page_title="电商评论细粒度情感分析", page_icon="📊", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("电商评论细粒度情感分析")
    st.write("用中文 BERT 判断评论总体倾向，用方面规则定位具体评价与原文片段。")
    st.caption("V1.0 展示版 · 默认总体模型基于合成评论训练，方面使用规则原型。")
    single, batch = st.tabs(["单条评论分析", "CSV 批量分析"])
    with single:
        single_review()
    with batch:
        batch_review()
    with st.expander("模型与技术说明"):
        st.markdown(
            "- **总体情感** · 中文 BERT 二分类，显示未校准的 Softmax 分数。"
            "\n- **方面情感** · 子句切分、方面关键词和邻近情感词，支持中性、正负并存和无法判断。"
            "\n- **运行环境** · PyTorch、Transformers、Streamlit、Plotly，本机推理。"
        )


if __name__ == "__main__":
    main()
