## Cross-Stage WiSE-FT Weight Merging & Paired Statistical Analysis

### 1. Reproduce Cross-Stage WiSE-FT Merging (Algorithm 2)

Copy `sievevl/build_wiseft_soup.py` from this add-on into the `sievevl/` directory of an extracted separated-weight bundle. Run the command from the bundle root in its Python environment, with the three input checkpoints at the paths shown. The command writes `./final.safetensors` in that directory. [Separated bundle guide](../SieveVL-0.8B-separated/README.md)

```bash
python -m sievevl.build_wiseft_soup \
  --base-dir ./base \
  --checkpoint Syn3.1k.safetensors=0.50 PureQA.safetensors=0.30 FrozenViT.safetensors=0.20 \
  --output ./final.safetensors \
  --cosine-matrix
```

### 2. Reproduce All 21 Paired Significance Tests (Supplementary Table S6)

Run this CPU-only command from `addon/` in a Python environment with `numpy`. It reads the bundled per-item prediction logs under `stats/per_item/`.

```bash
python stats/run_paired_stats.py --verify stats/inffus_significance_report.json
```
