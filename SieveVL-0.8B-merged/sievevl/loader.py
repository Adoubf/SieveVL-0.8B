"""Unified single-weight loader for SieveVL-0.8B (Merged Full-Weight & Separated Adapter)."""

import json
from pathlib import Path

from safetensors.torch import load_file
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Qwen3_5Model

from .model import SieveVLScorer, TARGETS

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _load_merged(pkg: Path, device: str) -> tuple[SieveVLScorer, AutoProcessor]:
    backbone_dir = pkg / "backbone"
    processor = AutoProcessor.from_pretrained(backbone_dir, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    backbone = Qwen3_5Model.from_pretrained(backbone_dir, local_files_only=True, dtype=torch.bfloat16)
    hidden = backbone.config.text_config.hidden_size
    model = SieveVLScorer(backbone=backbone, hidden_size=hidden, pointer_dim=128)
    heads_sd = load_file(str(pkg / "heads.safetensors"))
    expected = {"score.weight", "score.bias", "query.weight", "key.weight", "unit_bias.weight", "unit_bias.bias"}
    if set(heads_sd.keys()) != expected:
        raise ValueError(f"Unexpected head keys in heads.safetensors: {sorted(heads_sd.keys())}")
    heads = torch.nn.ModuleDict({
        "score": model.score,
        "query": model.query,
        "key": model.key,
        "unit_bias": model.unit_bias,
    })
    heads.load_state_dict(heads_sd, strict=True)
    return model.eval().to(device), processor


def _load_separated(pkg: Path, checkpoint: str | Path | None, device: str) -> tuple[SieveVLScorer, AutoProcessor]:
    from peft import LoraConfig, get_peft_model

    conf = json.loads((pkg / "settings.json").read_text(encoding="utf-8"))
    base_dir = pkg / "base"
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {base_dir}")

    ckpt_path = Path(checkpoint).resolve() if checkpoint is not None else (pkg / "final.safetensors")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Adapter checkpoint not found: {ckpt_path}")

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
        if "visual.merger." in name:
            param.requires_grad = True
        elif unfreeze_ids and any(f"visual.blocks.{bi}." in name for bi in unfreeze_ids):
            param.requires_grad = True

    model = SieveVLScorer(backbone=backbone, hidden_size=hidden, pointer_dim=128)
    trained_keys = {k for k, v in model.named_parameters() if v.requires_grad}
    if set(weights.keys()) != trained_keys:
        missing = sorted(trained_keys - set(weights.keys()))[:5]
        extra = sorted(set(weights.keys()) - trained_keys)[:5]
        raise ValueError(f"Tensor key mismatch for {ckpt_path.name}: missing={missing}, extra={extra}")
    model.load_state_dict(weights, strict=False)
    del base
    return model.eval().to(device), processor


def load(
    model_dir: str | Path | None = None,
    device: str = "cuda",
    checkpoint: str | Path | None = None,
) -> tuple[SieveVLScorer, AutoProcessor]:
    """Auto-detect merged or separated SieveVL-0.8B package and return (model, processor)."""
    pkg = Path(model_dir).resolve() if model_dir is not None else PACKAGE_ROOT
    if (pkg / "backbone").is_dir() and (pkg / "heads.safetensors").is_file():
        return _load_merged(pkg, device=device)
    return _load_separated(pkg, checkpoint=checkpoint, device=device)
