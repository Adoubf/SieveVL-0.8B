#!/usr/bin/env bash
# End-to-end reproduction script for all five public benchmarks using our single
# unified SieveVL-0.8B checkpoint (Information Fusion).
#
# Works identically out of the box on BOTH SieveVL-0.8B-merged and
# SieveVL-0.8B-separated packages (sievevl.loader auto-detects the format).
#
# Edit the dataset paths below (or pass via environment variables), then run:
#   bash eval/run_all_benchmarks.sh
#
# Optional: export READER_API_BASE="http://127.0.0.1:8000/v1" to also evaluate
# downstream frozen qwen3.8-27b-fp8 reading (otherwise scorer-only metrics run).

set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-$PKG_DIR/eval_outputs}"
DEVICE="${DEVICE:-cuda}"

# --- Configure local official dataset paths ---
MPDOC_CASES="${MPDOC_CASES:-/path/to/mpdocvqa/val.json}"
MPDOC_IMAGES="${MPDOC_IMAGES:-/path/to/mpdocvqa/images}"
VR_ANNO="${VR_ANNO:-/path/to/visual-rag/v2_anno.jsonl}"
VR_IMAGES="${VR_IMAGES:-/path/to/visual-rag/assets}"
VR_CLIP="${VR_CLIP:-$PKG_DIR/eval/manifests/visual_rag_clip_rankings.json}"
MRAG_DIR="${MRAG_DIR:-/path/to/mrag-bench}"
FUNSD_ZIP="${FUNSD_ZIP:-/path/to/FUNSD.zip}"
XFUND_DIR="${XFUND_DIR:-/path/to/xfund_zh_val_panels}"

MRAG_ARGS=()
if [[ -n "${MRAG_OFFICIAL_EVAL_DIR:-}" ]]; then
  MRAG_ARGS+=(--official-eval-dir "$MRAG_OFFICIAL_EVAL_DIR")
fi
# Build XFUND_DIR with eval/prepare_xfund_panels.py using the official zh.val files.
READER_ARGS=()
if [[ -n "${READER_API_BASE:-}" ]]; then
  READER_ARGS+=(
    --reader-api-base "$READER_API_BASE"
    --reader-api-key "${READER_API_KEY:-EMPTY}"
    --reader-model "${READER_MODEL:-qwen3.8-27b-fp8}"
  )
fi

echo "=== 1. MP-DocVQA Val-238 (Table 3B) — 81.51% H@1 / 91.60% H@2 / 0.9069 ANLS (Test Global #1: 0.9165) ==="
python "$PKG_DIR/eval/eval_mpdocvqa.py" \
  --cases "$MPDOC_CASES" --images-dir "$MPDOC_IMAGES" \
  --question-ids "$PKG_DIR/eval/manifests/mpdocvqa_val238_ids.json" \
  --max-side 1536 --device "$DEVICE" \
  "${READER_ARGS[@]}" \
  --output-dir "$OUT_ROOT/mpdocvqa"

echo "=== 2. Visual-RAG Same-Species All-374 (Table 4) — 34.49% H@1 / 61.50% H@5 / 70.32% H@10 ==="
python "$PKG_DIR/eval/eval_visual_rag.py" \
  --anno-jsonl "$VR_ANNO" --images-dir "$VR_IMAGES" --clip-rankings "$VR_CLIP" \
  --device "$DEVICE" \
  --output-dir "$OUT_ROOT/visual_rag"

echo "=== 3. MRAG-Bench N=1,353 (Table 5) — 65.48% G@1 / 94.44% G@3 / 0.7455 AUROC / 57.13% (-48.3% tok at tau=0) ==="
python "$PKG_DIR/eval/eval_mrag_bench.py" \
  --data-dir "$MRAG_DIR" --device "$DEVICE" "${MRAG_ARGS[@]}" \
  "${READER_ARGS[@]}" \
  --output-dir "$OUT_ROOT/mrag_bench"

echo "=== 4. FUNSD Zero-Shot English Full-Page (Table 6A, 42 pages / 84 Qs) — 95.24% Band@1 / 0.6336 citF1 / 0.8775 Cascade ANLS (-88.0% tok) ==="
python "$PKG_DIR/eval/eval_funsd_fullpage.py" \
  --funsd-zip "$FUNSD_ZIP" \
  --cases-jsonl "$PKG_DIR/eval/manifests/funsd_42pages_84q.jsonl" \
  --device "$DEVICE" \
  "${READER_ARGS[@]}" \
  --output-dir "$OUT_ROOT/funsd"

echo "=== 5. XFUND-zh Page-Held-Out Grounding (Table 6B) — 98.94% Exact (93/94) / 98.18% Unseen / 0.9645 ANLS ==="
python "$PKG_DIR/eval/eval_xfund_panel.py" \
  --data-dir "$XFUND_DIR" --device "$DEVICE" --measure-full-panel \
  "${READER_ARGS[@]}" \
  --output-dir "$OUT_ROOT/xfund_zh"

echo "All 5 official benchmark evaluations completed! Summaries written under: $OUT_ROOT"
