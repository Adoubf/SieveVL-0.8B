# SieveVL-0.8B

**面向检索增强生成的多模态证据重排序与定位模型**

[评测榜单](#mp-docvqa-评测榜单) · [权重下载](#权重下载) · [实验复现](#实验复现) · [English](README.md)

SieveVL 基于 Qwen3.5-0.8B，一次前向推理即可为候选文档页和图像排序、验证查询与图像的相关性，并定位页内证据区域，供下游阅读器生成答案。

## MP-DocVQA 评测榜单

**在 MP-DocVQA 隐藏测试集上以 0.9165 答案 ANLS 排名第 1。** SieveVL-0.8B 负责筛选证据，冻结的 Qwen3.8-27B-FP8 阅读器负责生成答案。在同一组 5,019 道测试题中，SieveVL 的页面预测准确率为 **87.05%**。

![ICDAR RRC MP-DocVQA 隐藏测试集榜单前六名。SieveVL-0.8B 搭配冻结的 27B 阅读器，以 0.9165 答案 ANLS 排名第 1。](assets/mp-docvqa-leaderboard.svg)

*ICDAR 鲁棒阅读竞赛，挑战 17，任务 4。榜单核对日期为 2026-12-09。*

## 权重下载

两种格式使用同一个训练检查点。可以按下表选择，也可以浏览 [v1.0 发布页](../../releases/tag/v1.0)。

| 下载 | 适用场景 | 使用指南 |
| --- | --- | --- |
| [融合版 ZIP](../../releases/download/v1.0/SieveVL-0.8B-merged.zip) | 直接运行推理，LoRA 已合入 BF16 主干。 | [融合版指南](SieveVL-0.8B-merged/README.md) |
| [分离版 ZIP](../../releases/download/v1.0/SieveVL-0.8B-separated.zip) | 检查基座与训练权重，或在本地复现融合步骤。 | [分离版指南](SieveVL-0.8B-separated/README.md) |

解压前请将 ZIP 的 SHA-256 与清单中的对应条目核对。以融合版为例，Windows PowerShell 使用 `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip`，Linux 使用 `sha256sum SieveVL-0.8B-merged.zip`。[ZIP 校验清单](SHA256SUMS.txt)

## 实验复现

- **推理与基准评测** — 使用包内示例和评测清单运行页面筛选、图像重排序与区域定位。[使用指南](SieveVL-0.8B-merged/USAGE.md)
- **权重融合与统计检验** — 复现跨阶段 WiSE-FT 融合，用随附的逐样本预测重新运行全部 21 项配对显著性检验。[复现附录](addon/README.md)

## 许可

SieveVL 的原创推理代码与评测代码采用 MIT 许可证。[MIT 许可证](LICENSE)

随包分发的 Qwen3.5-0.8B 组件及基于 Qwen 的模型权重采用 Apache-2.0。[Apache-2.0 许可证](SieveVL-0.8B-merged/LICENSE-Qwen)
