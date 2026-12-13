# V1.0 总体情感实验

实跑日期为 2026-12-13。完整指标、数据快照哈希与拆分组编号见 [原始评估 JSON](v1-metrics.json)。

## 样本与评估

[原创生成器](../scripts/make_demo_data.py)用 20 组正负匹配表达、8 个商品词和 2 种上下文生成 640 条中文合成评论，正负各半。规范化后无空白、非法标签、冲突或完全重复。固定种子 42，按表达模板族整体划分。训练、验证、测试分别为 512、64、64 条，各集合正负样本各半，模板组交集为空。商品名称和表达风格在各集合可能重复，测试仅有两个模板组。

预训练模型为 [Google 中文 BERT](https://huggingface.co/google-bert/bert-base-chinese)（Apache-2.0），固定修订 `8f23c25b06e129b6c986331a13d8d025a92cf0ea`。实际下载的 safetensors SHA-256 为 `3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3`，与[上游文件页](https://huggingface.co/google-bert/bert-base-chinese/blob/main/model.safetensors)一致。

Python 3.11.3、PyTorch 2.14.1+cu126、Transformers 4.51.3、RTX 4060 Laptop GPU。全参数微调采用 AdamW、学习率 3e-5、Batch Size 8、最大 96 tokens，BF16 混合精度，共 2 轮。验证 Macro-F1 两轮均为 1.000，平分时保留第 1 轮。记录的训练评估流程用时 14.39 秒，PyTorch CUDA 峰值分配 1972.91 MiB。

## 留出测试集结果

| 模型 | 样本数 | Accuracy | Macro-F1 | 混淆矩阵（负向、正向） |
| --- | ---: | ---: | ---: | --- |
| 中文 BERT 微调 | 64 | 1.000 | 1.000 | `[[32, 0], [0, 32]]` |
| 字符 TF-IDF + 逻辑回归 | 64 | 0.750 | 0.733 | `[[32, 0], [16, 16]]` |

混淆矩阵的行对应真实标签，列对应预测标签。指标适用范围仅为此次合成数据拆分，真实商品评论上的表现需要另行评估。方面规则使用原创功能样例验证，多标签方面模型的训练与基于金标准的指标待完成。

## 数据授权核验

- `online_shopping_10_cats` 现有授权仅覆盖本地核验，SemEval 中文手机和相机试验语料的训练许可仍待确认。
- `kw1004/Chinese-English-Product-Review-Dataset` 固定版本 `fba34d617e6ed633f21d72efe50233b4ea4d63e4` 的数据卡标 MIT，实际压缩包位于包根目录的 `LICENSE.txt` 标 CC BY-NC 4.0。该版本未用于训练、评估或示例。来源见 [发布者数据卡](https://huggingface.co/datasets/kw1004/Chinese-English-Product-Review-Dataset)。
