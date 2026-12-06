# SieveVL-0.8B — Usage & Paper Reproduction Guide / 使用与论文复现指南

This guide explains how to install dependencies, run single-pass inference across all four evidence modalities, fold the separated weights into a standalone merged checkpoint, and reproduce all five public benchmarks reported in the SieveVL preprint using our **single unified SieveVL-0.8B checkpoint**. [arXiv:2611.40413](https://arxiv.org/abs/2611.40413)

本指南提供 **SieveVL-0.8B** 单一统一最终权重的环境配置、四类多模态推理接口、分开权重转融合权重以及全部五个公开基准测试复现的完整操作步骤。

---

## 1. Environment Setup / 环境配置

Tested with Python `3.12.16`, PyTorch `2.10.0+cu128`, Transformers `5.14.1`, Safetensors `0.8.0` on NVIDIA A100-80GB (single-model inference requires only **~2.5 GB VRAM**).

```bash
conda create -n sievevl python=3.12 -y
conda activate sievevl
pip install -r requirements.txt
```

> **China mirror acceleration / 国内镜像加速**:
> ```bash
> pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```
> - **Merged Full-Weight package (`SieveVL-0.8B-merged.zip`)** has **zero `peft` dependency**.
> - **Separated Weight package (`SieveVL-0.8B-separated.zip`)** requires `peft==0.21.2` (already listed in its `requirements.txt`).

---

## 2. Two Release Formats / 两个权重发布包说明

Both archives deliver the **exact same unified checkpoint** (`52,026,882` trained parameters across `432` aligned tensors — `378` FP32 LoRA/head tensors + `54` BF16 visual tensors — obtained via zero-training cross-stage WiSE-FT merging `0.50 Syn3.1k + 0.30 PureQA + 0.20 Frozen-ViT`, adapter SHA-256 `162e84757c4163ecbac92198c002216e5d232445b1effdaa7f2e206f906a0813`):

- **Parameter count note / 参数量口径**: `0.873B` (`873,438,784`) follows the official `Qwen/Qwen3.5-0.8B` base checkpoint count (including `20,452,864` unused multi-token prediction `mtp.*` weights). Excluding unused `mtp.*`, the instantiated scorer contains **`864,072,770`** parameters (`0.864B`) with separated LoRA adapters and **`853,250,114`** parameters (`0.853B`) after LoRA folding in the merged package.

| Release Archive | Internal Layout | Recommended Use |
|---|---|---|
| **`SieveVL-0.8B-merged.zip`** | `backbone/` (`473` BF16 `Qwen3_5Model` tensors with all 372 LM LoRA matrices folded + 54 trained visual tensors baked in, `852,985,920` params) + `heads.safetensors` (`6` FP32 dual-head tensors, `264,194` params) | Direct deployment, Hugging Face Hub upload, zero `peft` dependency, single-command loading |
| **`SieveVL-0.8B-separated.zip`** | Untouched `base/` (`Qwen/Qwen3.5-0.8B`) + `final.safetensors` (`432` trained tensors in native dtypes: `378` FP32 + `54` BF16) + `sievevl/merge_to_full.py` | Reference scoring without BF16 LoRA-folding rounding, auditing weight diffs vs. base `Qwen/Qwen3.5-0.8B`, local bit-exact merged export |

> **Numerical precision note / 数值精度说明**: Folding FP32 LoRA updates into BF16 linear projections introduces small BF16 quantization differences (observed maximum absolute differences of `0.1015625` on MRAG query 124 image-pair logits and `0.0625` on the tested 1536 px MP-DocVQA page logits, with matching Top-1/Top-2 rankings, $\tau=0$ filtering, and pointer selections on the tested inputs). Use `SieveVL-0.8B-separated.zip` to preserve the exact native FP32 LoRA/head tensors without folding drift; note that full end-to-end 27B reader metrics also depend on the downstream frozen reader serving stack.

---

## 3. Quick Inference CLI / 命令行快速推理

Every command below works **identically** inside either unzipped package (`sievevl.loader.load()` automatically detects merged vs. separated layout).

### 3.1 Multi-Page Document Routing (`--mode page`, MP-DocVQA)
```bash
python -m sievevl.score \
  --mode page \
  --max-side 1536 \
  --question "What is the invoice total?" \
  --images page0.jpg page1.jpg page2.jpg page3.jpg
```

### 3.2 Fine-Grained Natural Image Reranking (`--mode image`, Visual-RAG)
```bash
python -m sievevl.score \
  --mode image \
  --question "Which image shows the dorsal wing spots?" \
  --images cand0.jpg cand1.jpg cand2.jpg
```

### 3.3 Query–Candidate Image-Pair Verification & Zero-Threshold Filtering (`--mode pair`, MRAG-Bench)
```bash
python -m sievevl.score \
  --mode pair \
  --tau 0.0 \
  --query-image query.jpg \
  --question "Among the listed characteristics, which one is least likely to occur to this fruit following oxidation?" \
  --options '{"A":"Browning","B":"Softening","C":"White mold","D":"Green-bluish flesh"}' \
  --images pool0.jpg pool1.jpg pool2.jpg pool3.jpg pool4.jpg
```
Output includes `cand_filter_top3` (all candidates with logit `>= 0.0`, capped at 3) and `abstain: true` when `max(logits) < 0.0`.

### 3.4 Intra-Page Region Grounding (`--mode region`, FUNSD / XFUND)
```bash
python -m sievevl.score \
  --mode region \
  --question 'What is the value for "COST CENTER NUMBER"?' \
  --images band0.png \
  --boxes '[[201,45,580,91],[321,133,507,153],[89,135,234,153],[359,179,390,197],[95,182,261,199]]'
```
Output includes `support_logit`, `support_prob`, `region_logits`, `region_probs`, and selected indices at `gamma=0.50` and `gamma=0.25`.

---

## 4. Python API / Python 代码调用

```python
from PIL import Image
from sievevl import load, score_candidate, score_image_pair, score_pages, score_region

# Auto-detects merged or separated package layout
model, processor = load(device="cuda")

# 1. Multi-page document ranking at 1536 px
pages = [Image.open(f"page{i}.jpg").convert("RGB") for i in range(4)]
logits = score_pages(model, processor, "What is the document date?", pages, max_side=1536)

# 2. Intra-page pointer localization over pixel [x1, y1, x2, y2] boxes
res = score_region(
    model,
    processor,
    'What is the value for "COST CENTER NUMBER"?',
    pages[0],
    boxes_xyxy=[[89, 135, 234, 153], [359, 179, 390, 197]],
)
print(res["support_logit"], res["region_probs"])
```

---

## 5. Folding Separated Weights Locally (Separated Package Only)

To convert `SieveVL-0.8B-separated/` into a standalone PEFT-free merged package locally:

```bash
python -m sievevl.merge_to_full --output-dir ./exported_sievevl_merged
```

---

## 6. Reproducing All Five Official Benchmarks / 全部五个公开基准复现

All evaluation scripts live under `eval/`. Every script runs scorer-only evaluation out of the box (no reader server required), and the four reader benchmarks can also evaluate downstream accuracy with an OpenAI-compatible frozen 27B reader (e.g., vLLM serving `qwen3.8-27b-fp8`) when `--reader-api-base` is supplied.

Image-token costs require the reader to return a nonnegative integer in `usage.prompt_tokens_details.image_tokens` for each request. A measured zero is retained. A missing count in any contributing request makes its per-question cost and the aggregate mean `null`. Percentage savings require a complete, positive measured baseline for the same questions and configuration.

### 6.1 MP-DocVQA (ICDAR RRC Challenge 17 Task 4 — Table 3)
- **Official Data**: `lmms-lab/MP-DocVQA` parquet shards (`val-*.parquet`, `test-*.parquet`) or official JSON + page images. The exact 238 controlled Val Multi-Page question IDs (Table 3B, 1,459 pages out of the 5,187-question official val split) are bundled in `eval/manifests/mpdocvqa_val238_ids.json`.
```bash
# Controlled Val-238 (Table 3B; switch --reader-policy cascade for 1.06-page cascade)
python eval/eval_mpdocvqa.py \
  --cases /path/to/MP-DocVQA/data --split-prefix val \
  --question-ids eval/manifests/mpdocvqa_val238_ids.json \
  --max-side 1536 --reader-policy ranked_top2 \
  --reader-api-base http://127.0.0.1:8000/v1 --reader-model qwen3.8-27b-fp8 \
  --output-dir outputs/mpdocvqa_val238

# Official Hidden Test (Table 3A, N=5,019) RRC JSON submission generator
python eval/eval_mpdocvqa.py \
  --cases /path/to/MP-DocVQA/data --split-prefix test \
  --max-side 1536 --reader-policy ranked_top2 \
  --reader-api-base http://127.0.0.1:8000/v1 --reader-model qwen3.8-27b-fp8 \
  --output-dir outputs/mpdocvqa_test5019
```
- **Paper Targets**:
  - Hidden Test (`N=5,019`, Global #1): **0.9165 ANLS**, **87.05% standalone 0.873B Page Accuracy**, **1.70 pages/Q** (−66.7%).
  - Val Multi-Page (`N=238`, 1536 px): **81.51% Hit@1**, **91.60% Hit@2**, **0.8893 MRR** (1280 px: 92.86% Hit@2, 0.8914 MRR); Ranked Top-2 **0.9069 ANLS / 84.87% EM** (+4.80 pp vs. All-Pages); Cascade 1.06p **0.8946 ANLS / 84.03% EM** (−62.1% tokens).

### 6.2 Visual-RAG Same-Species (SIGIR 2026 Table 2 Protocol — Table 4)

The package includes the 374 question IDs and frozen CLIP order for every candidate pool. The evaluator matches stripped UTF-8 question text by SHA-256 and identifies the original 50 questions even when the annotation rows are reordered. Use the official v2 annotations and the extracted iNaturalist 2021 train image root containing the species directories. On original images the evaluator applies EXIF rotation, RGB conversion, Lanczos resizing to a maximum side of 512 pixels and a quality-92 JPEG round trip. Files named by a 24-character image UID with a .jpg extension are treated as prepared reference JPEGs. For a gallery split across disks, repeat `--images-dir`. An optional `--clip-rankings` accepts a compatible JSON file or directory of ranking shards. The evaluator checks question and candidate IDs before scoring.

Table 4 uses the separated weights, BF16, a batch size of 24 (the default), and an A100 MIG 2g.20gb. With the same inputs and batch size on a full A100 80 GB, the measured All-374 Hit@1, Hit@5 and Hit@10 were 34.76%, 62.30% and 70.32%. The summary records the device and batch size.

```bash
python eval/eval_visual_rag.py \
  --anno-jsonl /path/to/visual-rag/v2_anno.jsonl \
  --images-dir /path/to/visual-rag/assets \
  --output-dir outputs/visual_rag
```
- **Paper Targets**:
  - `All-374`: **34.49% H@1**, **13.19% R@5**, **30.86% N@5**, **61.50% H@5**, **28.62% N@10**, **70.32% H@10** (surpasses 2.44× Utility-2B on 5/6 metrics and 10× Reranker-8B on H@10).
  - `Comp-373`: **34.58% H@1**, **70.24% H@10**; `Orig-50`: **38.00% H@1**.

### 6.3 MRAG-Bench (ICLR 2025, `N=1,353` — Table 5)
```bash
python eval/eval_mrag_bench.py \
  --data-dir /path/to/mrag-bench \
  --reader-api-base http://127.0.0.1:8000/v1 --reader-model qwen3.8-27b-fp8 \
  --output-dir outputs/mrag_bench
```
Each policy writes a JSON file under `outputs/mrag_bench/predictions/` with the verbatim response, submitted answer letter, and automatic raw-text choice. The reported policy accuracy uses the submitted letter. The audit counts unresolved answers as incorrect on the full denominator for each input. To run the original evaluator, use the official MRAG-Bench checkout at revision `4ae2241fdc5a9505f63dbae230e50a3097296af0`. Its scorer imports `numpy`, `tqdm` and `openai==0.28.1`. The following command writes the official results for the parseable inputs and records their denominators separately. It uses the automatic stage offline. Pass the same `--official-eval-dir` to the live evaluator to run it for every policy.

```bash
python eval/score_mrag_official.py \
  --predictions outputs/mrag_bench/predictions/cand_filter_tau0.json \
  --official-eval-dir /path/to/MRAG-Bench/eval \
  --output-dir outputs/mrag_bench/official/cand_filter_tau0
```

The fixed candidate filter yielded 773 correct system answers out of 1,353, with zero unresolved system choices. Automatic parsing of the original reader text yielded 758 correct out of 1,353, with 21 unresolved. AP uses all tied scores at each distinct max-logit threshold with a gold-present pool as the positive class.

- **Paper Targets**:
  - Retrieval & Empty-Pool Detection: **65.48% Gold@1**, **94.44% Gold@3**, **0.7983 MRR**, **0.7455 AUROC**, **0.7878 AUPRC**.
  - Frozen 27B Reader (system choices submitted to `score.py`, 0 unresolved): Top-3 **57.06%** (676.7 img tok); Deterministic Filter ($\tau=0$) **57.13%** (Gold-756 63.10%, NoGold-597 49.58%, **350.1 img tok**, **−48.3%** tokens, 1.05 images/Q).

### 6.4 FUNSD Zero-Shot English Full-Page Pruning (ICDAR 2019 — Table 6A)
- **Official Data**: Official `FUNSD.zip` paired with the bundled Table 6A frozen split manifest `eval/manifests/funsd_42pages_84q.jsonl` (42 test pages, 84 unambiguous 1-to-1 questions; auto-selected by default).
```bash
python eval/eval_funsd_fullpage.py \
  --funsd-zip /path/to/FUNSD.zip \
  --cases-jsonl eval/manifests/funsd_42pages_84q.jsonl \
  --reader-api-base http://127.0.0.1:8000/v1 --reader-model qwen3.8-27b-fp8 \
  --output-dir outputs/funsd
```
- **Paper Targets (`N=84` Qs across 42 test pages, 0 English form training examples)**:
  - Localization: **95.24% Band@1**, **0.6336 citF1**.
  - Self-Verifying Cascade (`pad32`): **0.8775 ANLS**, **59.52% EM**, **0.00% abstention**, **90.2 img tok** (**−88.0%** vs. Full Page 748.4 tok, +0.99 pp vs. Full Page 0.8676 ANLS).

### 6.5 XFUND-zh Page-Held-Out Grounding (Table 6B)
Download `zh.val.json` and `zh.val.zip` from the official XFUND v1.0 release. The preparation command uses the bundled page, crop, and entity manifest, checks source-image and crop-pixel hashes, then creates the 47 panels and their 94 questions. [XFUND release](https://github.com/doc-analysis/XFUND/releases/tag/v1.0)

```bash
python eval/prepare_xfund_panels.py \
  --annotations /path/to/XFUND/zh.val.json --images-zip /path/to/XFUND/zh.val.zip \
  --output-dir /path/to/xfund_zh_panels
python eval/eval_xfund_panel.py --measure-full-panel \
  --data-dir /path/to/xfund_zh_panels \
  --reader-api-base http://127.0.0.1:8000/v1 --reader-model qwen3.8-27b-fp8 \
  --output-dir outputs/xfund_zh
```
The frozen split compares each evaluation prompt with the Chinese region prompts from Round 2 and Chinese region and strip prompts from the unified training set. Matching uses the training control-token escaping function and preserves punctuation and whitespace. Each field ID is bound to its prompt hash. The summary gives exact counts, pooled citation micro-F1, and mean per-question citation F1 for both groups. The full-panel switch sends one additional request per question to the same reader with the identical prompt and encoding to measure paired token savings. Omitting it yields a `null` savings rate.

- **Paper Targets (`N=94` Qs across 47 unseen pages)**:
  - **98.94% Overall Exact (93/94)**, **0.9973 micro-F1**, **100.0% Seen Exact (39/39)**, **98.18% Strictly Unseen Exact (54/55, 0.9939 mean per-question F1)**, **0.9645 27B ANLS**, **95.74% 27B EM**, **86.0 img tok** (−45.8%).

---

## 7. Integrity Check / 文件完整性校验

Verify every file inside the unzipped directory:
```bash
sha256sum -c SHA256SUMS.txt
```
