"""Fold the separated SieveVL-0.8B checkpoint into a standalone merged full-weight package.

Folds all 372 LM LoRA matrices into the BF16 Qwen3_5Model projections, preserves all
54 trained visual tensors (top-4 ViT blocks 8..11 + visual.merger), and saves the
6 float32 dual-head tensors to heads.safetensors. Zero PEFT dependency is needed at inference.
"""

import argparse
import json
from pathlib import Path
import shutil

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from .model import SieveVLScorer, TARGETS

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def export_merged(base_dir: Path, ckpt_path: Path, settings_path: Path, out_dir: Path) -> dict:
    conf = json.loads(settings_path.read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(base_dir, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    base = Qwen3_5ForConditionalGeneration.from_pretrained(base_dir, local_files_only=True, dtype=torch.bfloat16)
    hidden = base.config.text_config.hidden_size
    vit_depth = base.config.vision_config.depth

    weights = load_file(str(ckpt_path))
    has_vit_top = any("visual.blocks." in k for k in weights)
    unfreeze_k = int(conf.get("unfreeze_vit_blocks", 4)) if has_vit_top else 0
    unfreeze_ids = set(range(max(0, vit_depth - unfreeze_k), vit_depth))

    backbone = get_peft_model(
        base.model,
        LoraConfig(
            r=int(conf.get("lora_rank", 16)),
            lora_alpha=int(conf.get("lora_alpha", 32)),
            target_modules=TARGETS,
            lora_dropout=float(conf.get("lora_dropout", 0.05)),
        ),
    )
    for name, param in backbone.named_parameters():
        if "visual.merger." in name or (unfreeze_ids and any(f"visual.blocks.{bi}." in name for bi in unfreeze_ids)):
            param.requires_grad = True

    model = SieveVLScorer(backbone=backbone, hidden_size=hidden, pointer_dim=128)
    trained_keys = {k for k, v in model.named_parameters() if v.requires_grad}
    if set(weights.keys()) != trained_keys:
        raise ValueError(f"Checkpoint keys do not match trainable scope ({len(weights)} vs {len(trained_keys)})")
    model.load_state_dict(weights, strict=False)

    merged_backbone = model.backbone.merge_and_unload()
    merged_backbone.to(dtype=torch.bfloat16)

    backbone_out = out_dir / "backbone"
    backbone_out.mkdir(parents=True, exist_ok=True)
    merged_backbone.save_pretrained(backbone_out, safe_serialization=True)
    processor.save_pretrained(backbone_out)

    head_keys = ("score.weight", "score.bias", "query.weight", "key.weight", "unit_bias.weight", "unit_bias.bias")
    head_sd = {k: model.state_dict()[k].detach().cpu().to(torch.float32).contiguous() for k in head_keys}
    save_file(head_sd, str(out_dir / "heads.safetensors"))

    out_conf = dict(conf)
    out_conf["weight_format"] = "merged_full"
    (out_dir / "settings.json").write_text(json.dumps(out_conf, indent=2) + "\n", encoding="utf-8")

    lic = base_dir / "LICENSE"
    if lic.is_file():
        shutil.copy2(lic, out_dir / "LICENSE-Qwen")

    del merged_backbone, model, backbone, base
    return {"model": "SieveVL-0.8B", "out_dir": str(out_dir), "head_tensors": len(head_sd)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=PACKAGE_ROOT / "base")
    parser.add_argument("--checkpoint", type=Path, default=PACKAGE_ROOT / "final.safetensors")
    parser.add_argument("--settings", type=Path, default=PACKAGE_ROOT / "settings.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    info = export_merged(args.base_dir, args.checkpoint, args.settings, args.output_dir)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
