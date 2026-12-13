# V1.0 项目架构

```mermaid
flowchart LR
    raw["已标注 CSV"] --> cleaning["文本规范化、冲突隔离与去重"]
    cleaning --> split["固定训练 / 验证 / 测试划分"]
    split --> fine["中文 BERT 二分类微调"]
    split --> base["字符 TF-IDF + 逻辑回归"]
    fine --> val["按验证集 Macro-F1 选择轮次"]
    val --> artifact["本地 safetensors 检查点"]
    val --> metrics["留出测试集评估"]
    base --> metrics
    input["Streamlit 单条评论或示例"] --> normalize["检查字符上限与空白"]
    csv["CSV 上传"] --> check["文件与逐行检查"]
    check --> normalize
    normalize --> infer["总体情感推理"]
    artifact --> infer
    normalize --> aspect["方面词匹配与子句情感规则"]
    infer --> view["总体分数、方面情感与评论证据"]
    aspect --> view
    view --> stats["批量分布、逐行结果与 CSV 导出"]
```

训练、数据准备、推理和界面分别位于 `train.py`、`sentiment_data.py`、`overall.py` / `analysis.py` 和 `frontend/app.py`。方面原型由 `aspects.py` 提供，返回方面类别、极性和文本片段。后续可以用有授权的多标签方面识别模型和方面条件情感模型替换此原型，并沿用界面数据契约。产品质量是六个方面之一。

总体训练使用 CSV 的 `review` 和二元 `label`，支持 `cat` 与 `group`。设置 `group` 时，按组留出 20%，再将留出组平分为验证集和测试集。缺少 `group` 时，在同文隔离、冲突过滤和去重后按总体情感标签分层。真实研究需要使用商品、评论来源等可核验的分组元数据，排查近重复后固定划分。
