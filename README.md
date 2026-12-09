# SieveVL-0.8B

**Multimodal evidence reranking and localization for retrieval-augmented generation**

[Leaderboard](#mp-docvqa-leaderboard) · [Model downloads](#model-downloads) · [Reproduction](#reproduction) · [简体中文](README.zh-CN.md)

Built on Qwen3.5-0.8B, SieveVL ranks candidate document pages and images, verifies query–image pairs, and locates relevant regions in one forward pass. A downstream reader uses the selected evidence to answer the question.

## MP-DocVQA leaderboard

**#1 on the MP-DocVQA hidden test with 0.9165 answer ANLS.** SieveVL-0.8B selects evidence for a frozen Qwen3.8-27B-FP8 reader. The SieveVL page selector achieved **87.05% page prediction accuracy** across the same 5,019 test questions.

![The top six of the ICDAR RRC MP-DocVQA hidden-test leaderboard. SieveVL-0.8B with a frozen 27B reader ranks first with 0.9165 answer ANLS.](assets/mp-docvqa-leaderboard.svg)

*ICDAR Robust Reading Competition, Challenge 17, Task 4. Standings verified on 2026-12-09.*

## Model downloads

Both packages use the same trained checkpoint. Pick a weight format below or browse the [v1.0 release](../../releases/tag/v1.0).

| Package | When to use it | Setup |
| --- | --- | --- |
| [Merged ZIP](../../releases/download/v1.0/SieveVL-0.8B-merged.zip) | Run inference with LoRA already folded into the BF16 backbone. | [Merged weights guide](SieveVL-0.8B-merged/README.md) |
| [Separated ZIP](../../releases/download/v1.0/SieveVL-0.8B-separated.zip) | Inspect the base and trained weights or reproduce the merge locally. | [Separated weights guide](SieveVL-0.8B-separated/README.md) |

Before extracting, compare the ZIP's SHA-256 with the matching entry in the checksum list. For the merged ZIP, run `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip` in PowerShell or `sha256sum SieveVL-0.8B-merged.zip` on Linux. [ZIP checksums](SHA256SUMS.txt)

## Reproduction

- **Inference and benchmarks** — Run page selection, image reranking, and region localization using the package examples and evaluation manifests. [Usage guide](SieveVL-0.8B-merged/USAGE.md)
- **Weight merging and statistics** — Reproduce cross-stage WiSE-FT and rerun all 21 paired significance tests from the bundled per-item predictions. [Reproduction add-on](addon/README.md)

## License

SieveVL's original inference and evaluation code is licensed under MIT. [MIT License](LICENSE)

The bundled Qwen3.5-0.8B components and Qwen-derived model weights are distributed under Apache-2.0. [Apache-2.0 License](SieveVL-0.8B-merged/LICENSE-Qwen)
