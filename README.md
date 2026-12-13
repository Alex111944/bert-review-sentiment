# 基于 BERT 的电商评论细粒度情感分析系统

给一条中文商品评论，查看总体正负倾向、被评价的方面、各方面的情感和对应的原文片段。

总体情感由微调后的 `bert-base-chinese` 二分类模型给出。方面识别与方面情感使用可解释的子句规则，覆盖产品质量、功能性能、包装配件、价格性价比、物流和售后。V1.0 的 BERT 实验基于项目原创的合成评论，用于验证训练到推理的流程。

## 本机启动

在项目根目录打开 PowerShell。已有可用 `.venv`、PyTorch 和训练输出时，只需设置模块路径和启动界面。

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

浏览器打开 [本地演示](http://127.0.0.1:8501)。命令行也可以运行同一分析流程。

```powershell
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
.\.venv\Scripts\python.exe -m review_risk.cli analyze "耳机音质清晰，做工扎实，但物流很慢。"
```

## 演示输入与输出

输入「耳机音质清晰，做工扎实，但物流很慢。」时，本机 CLI 实际得到总体正向（Softmax 79.3%），规则识别出功能性能正向、产品质量正向、物流负向。[更多完整实测输出](docs/v1-example-results.json)

单条页可以选择内置示例。批量页可上传 [示例 CSV](docs/v1-batch-example.csv)，接受 UTF-8 或 UTF-8 BOM 编码以及 `review` 或 `评论` 列，每批最多 500 条、2 MB。结果页显示总体和方面分布、评论明细与失败状态，可下载 UTF-8 BOM CSV。导出列包含总体分类、模型分数、截断标记及方面证据。

![单条评论分析实拍](docs/v1-single.png)

## 实测模型结果

同一合成留出测试集有 64 条评论。BERT 的 Accuracy / Macro-F1 为 **1.000 / 1.000**，字符 TF-IDF + 逻辑回归为 **0.750 / 0.733**。测试集仅有两个留出表达模板组，指标用于验证此流程，真实电商数据表现待评估。[实验设置与混淆矩阵](docs/V1_EXPERIMENT.md)

## 从零复现

需要 Python 3.11。以下为 Windows PowerShell 的 CPU 环境示例。有 NVIDIA GPU 时，可使用已在本机验证可用的 PyTorch CUDA 环境，或按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择可用轮子。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/make_demo_data.py
.\.venv\Scripts\python.exe -m review_risk.train --input data/processed/demo-reviews.csv --run-dir outputs/v1-demo --dataset-note "Synthetic Chinese demo reviews"
```

首次训练会从 Hugging Face 下载约 412 MB 的 Google 中文 BERT safetensors。已有本地预训练模型时，添加 `--base-model <模型目录>`。训练默认自动选择 CUDA/CPU，也可指定 `--device cuda` 或 `--device cpu`。重新训练时使用新的 `--run-dir`，通过环境变量 `REVIEW_SENTIMENT_RUN` 指向该路径后启动应用。初次安装权重完成后，界面从本地加载检查点。

训练输入为 UTF-8 CSV，必需列 `review,label`，其中 `0=负向，1=正向`，可选 `cat,group`。先规范空白、隔离冲突、去重，再固定划分。`group` 用于将同一表达模板或采样组整体划入一个集合。正常完成的输出含拆分清单、每轮验证分数、最终留出测试报告和 safetensors 检查点。

## 目录与验证

| 路径 | 内容 |
| --- | --- |
| `src/review_risk/` | CSV 审计与规范化、固定划分、模型训练、推理、方面规则、CLI |
| `frontend/app.py` | Streamlit 中文界面 |
| `scripts/make_demo_data.py` | 可复现的原创合成评论生成器 |
| `tests/` | 基础 CSV、方面与数据拆分回归测试 |
| `docs/` | 架构、实验、测试及演示材料 |
| `data/processed/`、`outputs/` | 本地数据、模型与评估产物 |

[架构图](docs/V1_ARCHITECTURE.md) · [实验结果](docs/V1_EXPERIMENT.md) · [测试报告](docs/V1_TEST_REPORT.md) · [公开展示建议](docs/V1_GITHUB.md)

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

## 局限与毕业设计衔接

- 原创合成评论由固定表达模板和商品词组合。留出结果只说明模型与系统能在这批样本上运行，真实评论需要单独的有授权语料与独立评估。
- 总体分类只有正负两类，混合评价也会得到一个总体倾向。Softmax 值未校准，长文本的总体分类会按训练使用的最大 token 数截断。
- 方面规则依赖明确关键词，可能遗漏隐含方面、反讽、跨句指代和复杂否定。未找到情感词时显示“无法判断”，显式中性和正负并存各自保留。
- 毕业设计后续优先完成真实语料授权与双人标注，然后验证多标签方面识别、方面条件情感分类及端到端指标。

预训练模型来源及许可证见 [Google 中文 BERT 模型卡](https://huggingface.co/google-bert/bert-base-chinese)。
