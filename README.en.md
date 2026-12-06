# SieveVL-0.8B

[简体中文](README.md)

SieveVL-0.8B is a multimodal evidence scorer built on Qwen3.5-0.8B. It supports multi-page document routing, image reranking, query–candidate image verification, and within-page region grounding. A single forward pass produces support and region scores for downstream readers in multimodal retrieval-augmented generation (RAG).

## Downloads

Both weight layouts come from the same trained checkpoint. Choose either package to run the scorer. [GitHub Release v1.0.0](https://github.com/Adoubf/SieveVL-0.8B/releases/tag/v1.0.0)

| Package | When to use it | Download | Guide |
| --- | --- | --- | --- |
| Merged weights | Deploy directly with LoRA folded into the BF16 backbone. Inference runs without PEFT. | [Download ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SieveVL-0.8B-merged.zip) | [Merged README](SieveVL-0.8B-merged/README.md) |
| Separated weights | Inspect the original LoRA, visual-layer, and scoring-head weights, or export merged weights locally. | [Download ZIP](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SieveVL-0.8B-separated.zip) | [Separated README](SieveVL-0.8B-separated/README.md) |

For the merged package, run `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip` in Windows PowerShell or `sha256sum SieveVL-0.8B-merged.zip` on Linux, then compare the result with the corresponding line in the checksum list. Extract the ZIP, open the resulting folder, and follow its guide. [Download SHA256SUMS.txt](https://github.com/Adoubf/SieveVL-0.8B/releases/download/v1.0.0/SHA256SUMS.txt)

## Paper and license

Haoyue Peng, Fanliang Hu, Yuan Liu, and Wenli Cai. *SieveVL-0.8B: Sub-Billion Dual-Granularity Multimodal Evidence Fusion, Zero-Threshold Calibration, and Cross-Stage Weight Merging for Retrieval-Augmented Generation*. *Information Fusion* (2026). The package READMEs include benchmark results and citation details. [BibTeX](SieveVL-0.8B-merged/README.md#citation)

The project is licensed under Apache-2.0. Each package includes the license for the Qwen base model. [License text](SieveVL-0.8B-merged/LICENSE-Qwen)
