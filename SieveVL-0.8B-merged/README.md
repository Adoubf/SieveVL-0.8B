---
language:
  - en
  - zh
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - multimodal-rag
  - multimodal-information-fusion
  - reranker
  - visual-grounding
  - document-vqa
  - visual-token-pruning
  - wise-ft
  - model-merging
  - qwen3.5
  - information-fusion
datasets:
  - lmms-lab/MP-DocVQA
  - uclanlp/MRAG-Bench
  - nielsr/funsd
  - microsoft/xfund
metrics:
  - anls
  - accuracy
  - mrr
  - roc_auc
  - f1
model-index:
  - name: SieveVL-0.8B-merged
    results:
      - task:
          type: document-question-answering
          name: MP-DocVQA Official Hidden Test (ICDAR RRC Challenge 17 Task 4, N=5,019)
        dataset:
          name: MP-DocVQA
          type: lmms-lab/MP-DocVQA
        metrics:
          - name: ANLS (SieveVL-0.8B + Frozen 27B, Global #1)
            type: anls
            value: 0.9165
          - name: Standalone 0.873B Page Accuracy (%)
            type: accuracy
            value: 87.05
      - task:
          type: image-retrieval
          name: Visual-RAG Same-Species (SIGIR 2026 Table 2, All-374)
        dataset:
          name: Visual-RAG Same-Species
          type: visual-rag
        metrics:
          - name: Hit@1 (%)
            type: accuracy
            value: 34.49
          - name: Hit@5 (%)
            type: accuracy
            value: 61.50
          - name: Hit@10 (%)
            type: accuracy
            value: 70.32
      - task:
          type: visual-question-answering
          name: MRAG-Bench (ICLR 2025, N=1,353)
        dataset:
          name: MRAG-Bench
          type: uclanlp/MRAG-Bench
        metrics:
          - name: Empty-Pool AUROC
            type: roc_auc
            value: 0.7455
          - name: Gold@1 (%)
            type: accuracy
            value: 65.48
          - name: 27B Reader Accuracy at tau=0 Filter (%)
            type: accuracy
            value: 57.13
      - task:
          type: visual-grounding
          name: Zero-Shot English FUNSD Full-Page Pruning (N=84)
        dataset:
          name: FUNSD
          type: nielsr/funsd
        metrics:
          - name: 27B Self-Verifying Cascade ANLS (-88.0% tokens)
            type: anls
            value: 0.8775
          - name: Band@1 (%)
            type: accuracy
            value: 95.24
      - task:
          type: visual-grounding
          name: Page-Held-Out Chinese XFUND Form Panels (N=94)
        dataset:
          name: XFUND-zh
          type: microsoft/xfund
        metrics:
          - name: Joint Exact Localization (%)
            type: accuracy
            value: 98.94
          - name: Strictly Unseen Prompt Exact (%)
            type: accuracy
            value: 98.18
          - name: 27B Reader ANLS
            type: anls
            value: 0.9645
---

# SieveVL-0.8B (Merged Weights)

Use this package to deploy the 853.3M-parameter scorer. The language-model LoRA updates and trained visual weights are already integrated into the BF16 backbone. The scoring heads are stored separately in FP32, and inference runs without PEFT.

**中文说明**　融合版可直接推理。解压后进入 `SieveVL-0.8B-merged`，用下方示例为文档页打分。更多推理模式和评测复现步骤见双语指南。[使用指南](USAGE.md)

[Release downloads](https://github.com/Adoubf/SieveVL-0.8B/releases/tag/v1.0.0)

## Quick start

Copy two document page images named `page0.jpg` and `page1.jpg` into the extracted `SieveVL-0.8B-merged` folder, or use your own image paths. Run the command from that folder with a CUDA-enabled PyTorch build.

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m sievevl.score --mode page --device cuda --question "What is the invoice total?" --images page0.jpg page1.jpg
```

The JSON output includes each page's `logits`, the zero-based `ranked_pages`, and `top2_reader_pages`. The bilingual guide covers the tested CUDA environment, image reranking, image-pair filtering, region grounding, and benchmark reproduction. [Usage guide](USAGE.md)

## Package contents

| Path | Contents |
| --- | --- |
| `backbone/` | BF16 scorer backbone, tokenizer, and processor configuration. |
| `heads.safetensors` | FP32 support and region scoring heads. |
| `eval/` | Benchmark scripts and evaluation manifests. |

Run `sha256sum -c SHA256SUMS.txt` from this folder to verify the extracted files. [File checksums](SHA256SUMS.txt)

> **Paper**: *SieveVL-0.8B: Sub-Billion Dual-Granularity Multimodal Evidence Fusion, Zero-Threshold Calibration, and Cross-Stage Weight Merging for Retrieval-Augmented Generation* (*Information Fusion*, 2026)  
> **Authors**: Haoyue Peng\*, Fanliang Hu\*, Yuan Liu, Wenli Cai (\*Equal contribution; Corresponding author: `wenli.cai@cqu.edu.cn`, School of Medicine, Chongqing University)

## Architecture Summary

- **Backbone & Parameter Count**: Built on `Qwen/Qwen3.5-0.8B` (`873.4M` official base checkpoint parameters including `20.5M` unused multi-token prediction `mtp.*` weights). Excluding unused `mtp.*`, the active scoring model has **`864.1M`** parameters (`864,072,770`) with separated LoRA adapters and **`853.3M`** parameters (`853,250,114`) after LoRA folding.
- **Trained Scope**: `52,026,882` parameters across `432` aligned tensors — top-4 ViT blocks `8..11` (`28.35M`, 48 BF16 tensors), `visual.merger` (`12.59M`, 6 BF16 tensors), 24-layer LM LoRA `r=16, alpha=32` (`10.82M`, 372 FP32 tensors), and dual support + bilinear pointer heads (`0.26M`, 6 FP32 tensors).
- **Single Non-Autoregressive Pass**: Simultaneously predicts a zero-threshold-calibrated item/page support logit $s_i$ (abstain/prune when $s_i < 0$) and bilinear intra-page region pointer logits $p_{i,k}$ over `<|object_ref_end|>` markers, cleanly decoupled from any frozen downstream reader (e.g., `qwen3.8-27b-fp8`).
- **Inference Footprint**: Only **~2.5 GB VRAM** in BF16 on a single GPU.

## Package Specification (Merged Full Weights)

- **Format**: Standalone merged full weights (`backbone/model.safetensors`: 473 BF16 tensors / `852,985,920` params + `heads.safetensors`: 6 FP32 tensors / `264,194` params; **`853,250,114` deployed parameters**)
- **PEFT Dependency**: None required at inference
- **Cross-Stage WiSE-FT Recipe**: `0.50 Syn3.1k + 0.30 PureQA + 0.20 Frozen-ViT` (`432` aligned tensors, `48` pretrained ViT tensors preserved for `Frozen-ViT`, exact `float64` interpolation)
- **Source Separated Adapter SHA-256**: `162e84757c4163ecbac92198c002216e5d232445b1effdaa7f2e206f906a0813`
- **Numerical Note**: Folding FP32 LoRA updates into BF16 linear projections introduces small BF16 quantization differences (observed maximum absolute differences of `0.1015625` on MRAG query 124 image-pair logits and `0.0625` on the tested 1536 px MP-DocVQA page logits, with matching Top-1/Top-2 rankings, $\tau=0$ filtering, and pointer selections on the tested inputs). To keep the 378 FP32 LoRA/head tensors unfolded, also see `SieveVL-0.8B-separated.zip`.

---

## Unified Single-Checkpoint Benchmark Results (Tables 3–6)

All results below are achieved by the **exact same single `SieveVL-0.8B` checkpoint** ahead of a frozen `qwen3.8-27b-fp8` reader (frozen evaluation split manifests for Table 3B Val-238 and Table 6A FUNSD-84 are bundled under `eval/manifests/`):

| Benchmark | Protocol | Key Headline Metrics | Token / Page Reduction |
|---|---|---|---|
| **MP-DocVQA Hidden Test** (Table 3A) | ICDAR RRC Task 4 ($N=5,019$, 25,630 pages, 2026-12-05) | **Global #1: 0.9165 ANLS**, **87.05%** standalone 0.873B Page Acc, P0–P4 `0.8935`, P5–P11 `0.8775`, P12–P19 `0.7717` (+2.95 pp vs. #2 on P5–P19) | **−66.7%** pages (`1.70` pages/Q) |
| **MP-DocVQA Val Multi-Page** (Table 3B) | $N=238$ (4–10 pages, 1536 px; `eval/manifests/mpdocvqa_val238_ids.json`) | **81.51% Hit@1**, **91.60% Hit@2**, **0.8893 MRR**; Ranked Top-2 **0.9069 ANLS / 84.87% EM** (+4.80 pp vs. All-Pages); Cascade 1.06p **0.8946 ANLS** | **−62.1%** visual tokens (Cascade `1,783.0` vs. `4,700.2`) |
| **Visual-RAG Same-Species** (Table 4) | SIGIR 2026 Table 2 (CLIP Top-20, All-374 / Comp-373, separated weights, A100 MIG 2g.20gb, batch 24) | All-374: **34.49% H@1**, **13.19% R@5**, **30.86% N@5**, **61.50% H@5**, **28.62% N@10**, **70.32% H@10** (beats 2.44× Utility-2B on 5/6 metrics & 10× 8B on H@10) | `0.853B` deployed (`0.873B` base) vs. `2.13B` / `8.77B` |
| **MRAG-Bench** (Table 5) | ICLR 2025 ($N=1,353$, official `score.py` on submitted system choices) | **65.48% G@1**, **94.44% G@3**, **0.7983 MRR**, **0.7455 AUROC** (`0.7878` threshold-grouped AP); Filter $\tau=0$: **57.13%** (Gold-756 `63.10%`, NoGold-597 `49.58%`) | **−48.3%** visual tokens (`350.1` vs. `676.7`, `1.05` imgs/Q) |
| **FUNSD Zero-Shot EN** (Table 6A) | ICDAR 2019 full pages ($N=84$ Qs, 42 pages; `eval/manifests/funsd_42pages_84q.jsonl`) | **95.24% Band@1**, **0.6336 citF1**; Self-Verifying Cascade: **0.8775 ANLS**, **59.52% EM**, **0.00% abstention** (+0.99 pp vs. Full Page `0.8676`) | **−88.0%** visual tokens (`90.2` vs. `748.4`) |
| **XFUND-zh Held-Out** (Table 6B) | 47 unseen pages ($N=94$ Qs) | **98.94% Exact (93/94)**, **0.9973 citF1**, **100.0% Seen (39/39)**, **98.18% Unseen (54/55, 0.9939 mean per-question F1)**, **0.9645 ANLS / 95.74% EM** | **−45.8%** visual tokens (`86.0` vs. `158.7`) |

---

## Citation

```bibtex
@article{peng2026sievevl,
  title={SieveVL-0.8B: Sub-Billion Dual-Granularity Multimodal Evidence Fusion, Zero-Threshold Calibration, and Cross-Stage Weight Merging for Retrieval-Augmented Generation},
  author={Peng, Haoyue and Hu, Fanliang and Liu, Yuan and Cai, Wenli},
  journal={Information Fusion},
  year={2026}
}
```

## License

Built upon `Qwen/Qwen3.5-0.8B` (Apache-2.0, included as `LICENSE-Qwen`). Model weights, inference package, and evaluation scripts are released under the **Apache-2.0** license.
