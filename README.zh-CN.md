# SieveVL-0.8B

[English](README.md)

SieveVL-0.8B 是基于 Qwen3.5-0.8B 的多模态证据打分模型，适用于多页文档筛选、图像重排序、查询与候选图像校验，以及页内区域定位。一次前向推理可输出候选项支持度和区域定位分数，供多模态检索增强生成（RAG）的下游阅读器使用。

## 下载与选型

两种权重布局来自同一个训练检查点。下载任意一种即可运行打分模型。[GitHub Release v1.0](https://github.com/Adoubf/SieveVL-0.8B/releases/tag/v1.0)

| 版本 | 适用场景 | 下载 | 使用指南 |
| --- | --- | --- | --- |
| 融合权重（Merged） | 直接部署。LoRA 已合入 BF16 主干，推理无需 PEFT。 | [下载 ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0/SieveVL-0.8B-merged.zip) | [融合版 README](SieveVL-0.8B-merged/README.md) |
| 分离权重（Separated） | 检查原始 LoRA、视觉层和评分头权重，或在本地导出融合权重。 | [下载 ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0/SieveVL-0.8B-separated.zip) | [分离版 README](SieveVL-0.8B-separated/README.md) |

以融合版为例，在 Windows PowerShell 用 `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip`，在 Linux 用 `sha256sum SieveVL-0.8B-merged.zip` 计算下载文件的哈希，再与清单中对应的一行比较。解压后进入同名目录，按使用指南运行。[下载 SHA256SUMS.txt](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0/SHA256SUMS.txt)

## 论文与许可

Haoyue Peng、Yuan Liu、Fanliang Hu、Lei Huang、Wenli Cai，*SieveVL: A Sub-Billion Dual-Granularity Evidence Reranker and Localizer for Multimodal Retrieval-Augmented Generation*，arXiv 预印本（2026）。 [arXiv:2611.40413](https://arxiv.org/abs/2611.40413)

```bibtex
@article{peng2026sievevl,
  title={SieveVL: A Sub-Billion Dual-Granularity Evidence Reranker and Localizer for Multimodal Retrieval-Augmented Generation},
  author={Peng, Haoyue and Liu, Yuan and Hu, Fanliang and Huang, Lei and Cai, Wenli},
  journal={arXiv preprint arXiv:2611.40413},
  year={2026}
}
```

SieveVL 的原创推理代码和评测代码采用 MIT 许可证。[MIT 许可证](LICENSE)

随包分发的 Qwen3.5-0.8B 组件及基于 Qwen 的模型权重采用 Apache-2.0。[Apache-2.0 许可证](SieveVL-0.8B-merged/LICENSE-Qwen)
