"""Cross-stage float64 WiSE-FT tensor alignment and linear weight merging for SieveVL-0.8B.

Implements Algorithm 2 from the Information Fusion paper:
  - Aligns Stage-1 frozen-ViT checkpoints (384 tensors: visual.merger, LM LoRA r=16, dual heads)
    with Stage-2 unfrozen top-4 ViT checkpoints (432 tensors) by populating the 48 missing
    top-4 ViT tensors (visual.blocks.8..11) verbatim from pretrained Qwen3.5-0.8B.
  - Accumulates the convex linear combination in exact float64 precision and casts back to
    native tensor dtype with finiteness checks.
  - Optionally computes the exact float64 pairwise LoRA cosine matrix across 372 LoRA tensors
    (Appendix A / Fig. A.1 / Supplementary Table S8).

Example (custom checkpoints):
    python -m sievevl.build_wiseft_soup \
        --base-dir ./base \
        --checkpoint Syn3.1k.safetensors=0.50 PureQA.safetensors=0.30 FrozenViT.safetensors=0.20 \
        --output ./final.safetensors

Example (official recipe directory):
    python -m sievevl.build_wiseft_soup \
        --base-dir ./base \
        --checkpoints-dir ./checkpoints \
        --recipe Soup-D \
        --output ./final.safetensors
"""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3_5ForConditionalGeneration

try:
    from .model import SieveVLScorer, TARGETS
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sievevl.model import SieveVLScorer, TARGETS

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Official six WiSE-FT screening recipes reported in Supplementary Table S3.
OFFICIAL_RECIPES: dict[str, dict[str, float]] = {
    "Soup-A": {"Syn3.1k": 0.70, "PureQA": 0.30},
    "Soup-B": {"Syn3.1k": 0.50, "PureQA": 0.50},
    "Soup-C": {"Syn3.1k": 0.50, "PureQA_fin": 0.50},
    "Soup-D": {"Syn3.1k": 0.50, "PureQA": 0.30, "Frozen-ViT": 0.20},
    "Soup-E": {"Syn3.1k": 0.40, "PureQA": 0.30, "Frozen-KD": 0.30},
    "Soup-F": {"Syn3.1k": 0.60, "Frozen-ViT": 0.25, "PureQA_fin": 0.15},
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def extract_pretrained_vit_top4(
    base_dir: Path, vit_top_keys: list[str], ref_sd: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Extract the 48 pretrained top-4 ViT tensors verbatim from Qwen3.5-0.8B."""
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_dir, local_files_only=True, dtype=torch.bfloat16
    )
    backbone = get_peft_model(
        base.model,
        LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS, lora_dropout=0.05),
    )
    vit_depth = base.config.vision_config.depth
    for name, param in backbone.named_parameters():
        if "visual.merger." in name or any(
            f"visual.blocks.{bi}." in name for bi in range(vit_depth - 4, vit_depth)
        ):
            param.requires_grad = True
    model = SieveVLScorer(backbone=backbone, hidden_size=base.config.text_config.hidden_size)
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    out = {k: trainable[k].detach().cpu().to(ref_sd[k].dtype).clone() for k in vit_top_keys}
    del model, backbone, base, trainable
    return out


def compute_lora_cosine_matrix(state_dicts: dict[str, dict[str, torch.Tensor]]) -> dict:
    """Compute exact float64 L2 norms and pairwise cosine similarities across all LoRA tensors."""
    names = list(state_dicts.keys())
    lora_keys = sorted(k for k in next(iter(state_dicts.values())).keys() if "lora_" in k)
    vecs = {}
    norms = {}
    for name in names:
        flat = np.concatenate([state_dicts[name][k].detach().cpu().to(torch.float64).numpy().ravel() for k in lora_keys])
        nrm = float(np.linalg.norm(flat))
        vecs[name] = flat
        norms[name] = round(nrm, 4)
    matrix = {}
    for a in names:
        matrix[a] = {
            b: round(float(np.dot(vecs[a], vecs[b]) / (np.linalg.norm(vecs[a]) * np.linalg.norm(vecs[b]))), 4)
            for b in names
        }
    return {"lora_tensors": len(lora_keys), "lora_params": int(len(next(iter(vecs.values())))), "l2_norms": norms, "cosine_matrix": matrix}


def merge_checkpoints(
    ckpt_weights: dict[str, tuple[Path, float]],
    base_dir: Path | None,
    output_path: Path,
    report_cosine: bool = False,
) -> dict:
    """Align and linearly merge checkpoints in float64 precision."""
    total_w = sum(w for _, w in ckpt_weights.values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"Merge weights must sum to 1.0 (got {total_w:.6f})")

    raw_sds = {name: load_file(str(path)) for name, (path, _) in ckpt_weights.items()}
    ref_sd = next((sd for sd in raw_sds.values() if len(sd) == 432), next(iter(raw_sds.values())))
    all_keys = sorted(ref_sd.keys())

    # Complete any 384-tensor Stage-1 checkpoints with the 48 pretrained top-4 ViT tensors
    stage1_sample = next((sd for sd in raw_sds.values() if len(sd) < len(all_keys)), None)
    base_vit: dict[str, torch.Tensor] = {}
    if stage1_sample is not None:
        if base_dir is None:
            raise ValueError("--base-dir is required when merging 384-tensor Stage-1 and 432-tensor Stage-2 checkpoints")
        vit_top_keys = sorted(set(all_keys) - set(stage1_sample.keys()))
        if len(vit_top_keys) != 48:
            raise ValueError(f"Expected 48 missing top-4 ViT tensors, found {len(vit_top_keys)}")
        base_vit = extract_pretrained_vit_top4(base_dir, vit_top_keys, ref_sd)

    full_sds: dict[str, dict[str, torch.Tensor]] = {}
    for name, sd in raw_sds.items():
        if len(sd) == len(all_keys):
            full_sds[name] = sd
        else:
            completed = dict(sd)
            completed.update(base_vit)
            if set(completed.keys()) != set(all_keys):
                raise ValueError(f"Key mismatch after ViT completion for {name}")
            full_sds[name] = completed

    merged: dict[str, torch.Tensor] = {}
    for k in all_keys:
        acc = None
        for name, (_, w) in ckpt_weights.items():
            t = full_sds[name][k].to(torch.float64) * float(w)
            acc = t if acc is None else acc + t
        out_t = acc.to(ref_sd[k].dtype).contiguous()
        if not torch.isfinite(out_t).all():
            raise ValueError(f"Non-finite merged tensor: {k}")
        merged[k] = out_t

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_path))

    result = {
        "output": str(output_path),
        "tensors": len(merged),
        "sha256": sha256_file(output_path),
        "weights": {name: w for name, (_, w) in ckpt_weights.items()},
    }
    if report_cosine:
        result["lora_alignment"] = compute_lora_cosine_matrix(full_sds)
    return result


def parse_checkpoint_arg(spec: str) -> tuple[str, Path, float]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected PATH=WEIGHT, got: {spec!r}")
    path_str, w_str = spec.rsplit("=", 1)
    p = Path(path_str)
    return p.stem, p, float(w_str)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=PACKAGE_ROOT / "base", help="Pretrained Qwen3.5-0.8B base directory")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Directory containing <name>/final.safetensors for --recipe")
    parser.add_argument("--recipe", choices=list(OFFICIAL_RECIPES.keys()), default="Soup-D", help="Official paper recipe (used with --checkpoints-dir)")
    parser.add_argument("--checkpoint", nargs="+", default=None, help="Explicit PATH=WEIGHT pairs (overrides --recipe)")
    parser.add_argument("--output", type=Path, required=True, help="Destination safetensors path")
    parser.add_argument("--cosine-matrix", action="store_true", help="Also report exact float64 LoRA cosine alignment matrix")
    args = parser.parse_args()

    if args.checkpoint:
        ckpt_weights = {}
        for idx, spec in enumerate(args.checkpoint):
            name, path, w = parse_checkpoint_arg(spec)
            key = name if name not in ckpt_weights else f"{name}_{idx}"
            ckpt_weights[key] = (path, w)
    else:
        ckpt_root = args.checkpoints_dir or (PACKAGE_ROOT / "checkpoints")
        recipe = OFFICIAL_RECIPES[args.recipe]
        ckpt_weights = {name: (ckpt_root / name / "final.safetensors", w) for name, w in recipe.items()}

    info = merge_checkpoints(ckpt_weights, args.base_dir, args.output, report_cosine=args.cosine_matrix)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
