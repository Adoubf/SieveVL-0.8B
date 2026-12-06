# SieveVL-0.8B

[English](README.en.md)

SieveVL-0.8B 是基于 Qwen3.5-0.8B 的多模态证据打分模型，适用于多页文档筛选、图像重排序、查询与候选图像校验，以及页内区域定位。一次前向推理可输出候选项支持度和区域定位分数，供多模态检索增强生成（RAG）的下游阅读器使用。

## 下载与选型

两种权重布局来自同一个训练检查点。下载任意一种即可运行打分模型。[GitHub Release v1.0.0](https://github.com/Adoubf/SieveVL-0.8B/releases/tag/v1.0.0)

| 版本 | 适用场景 | 下载 | 使用指南 |
| --- | --- | --- | --- |
| 融合权重（Merged） | 直接部署。LoRA 已合入 BF16 主干，推理无需 PEFT。 | [下载 ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SieveVL-0.8B-merged.zip) | [融合版 README](SieveVL-0.8B-merged/README.md) |
| 分离权重（Separated） | 检查原始 LoRA、视觉层和评分头权重，或在本地导出融合权重。 | [下载 ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SieveVL-0.8B-separated.zip) | [分离版 README](SieveVL-0.8B-separated/README.md) |

以融合版为例，在 Windows PowerShell 用 `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip`，在 Linux 用 `sha256sum SieveVL-0.8B-merged.zip` 计算下载文件的哈希，再与清单中对应的一行比较。解压后进入同名目录，按使用指南运行。[下载 SHA256SUMS.txt](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SHA256SUMS.txt)

## 论文与许可

Haoyue Peng、Fanliang Hu、Yuan Liu、Wenli Cai，*SieveVL-0.8B: Sub-Billion Dual-Granularity Multimodal Evidence Fusion, Zero-Threshold Calibration, and Cross-Stage Weight Merging for Retrieval-Augmented Generation*，*Information Fusion*（2026）。各版本的 README 收录了基准结果和引用信息。[BibTeX](SieveVL-0.8B-merged/README.md#citation)

项目采用 Apache-2.0 许可证，下载包附带 Qwen 基础模型的许可证。[许可证文本](SieveVL-0.8B-merged/LICENSE-Qwen)
