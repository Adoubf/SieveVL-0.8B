"""Unified CLI and Python inference API for SieveVL-0.8B.

Supports all four primary visual-evidence modes:
  - page   : multi-page document routing (MP-DocVQA, 1280/1536 px)
  - image  : single-image fine-grained reranking (Visual-RAG)
  - pair   : two-image Query + Candidate verification (MRAG-Bench)
  - region : intra-page candidate box localization (FUNSD / XFUND)
"""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from .loader import load
from .model import MARKER, build_image_pair_content, resize_max_side, serialize_candidate


def _last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    return attention_mask.shape[1] - 1 - attention_mask.flip(-1).argmax(-1)


@torch.inference_mode()
def score_pages(
    model,
    processor,
    question: str,
    images: list[Image.Image],
    max_side: int = 1536,
    batch_size: int = 4,
) -> list[float]:
    """Score document pages with the exact 'Document page k of N' prompt."""
    device = next(model.parameters()).device
    n_pages = len(images)
    out: list[float] = []
    for start in range(0, n_pages, batch_size):
        chunk = images[start:start + batch_size]
        prompts, resized = [], []
        for offset, img in enumerate(chunk):
            cand = {"page_idx": start + offset, "num_pages": n_pages}
            prefix, _, _ = serialize_candidate(question, "document_page", cand)
            prompts.append(processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prefix}, {"type": "image"}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
            resized.append(resize_max_side(img, max_side))
        inputs = processor(text=prompts, images=resized, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        last = _last_token_index(inputs["attention_mask"])
        with torch.autocast(device.type, dtype=torch.bfloat16):
            sup, _ = model(inputs, last, None, False)
        out.extend(float(x) for x in sup.float().tolist())
    return out


@torch.inference_mode()
def score_candidate(
    model,
    processor,
    question: str,
    image: Image.Image,
    max_side: int | None = None,
) -> float:
    """Score a single natural image candidate (Visual-RAG schema)."""
    device = next(model.parameters()).device
    prefix, _, _ = serialize_candidate(question, "image", {})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": prefix}, {"type": "image"}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    img = resize_max_side(image, max_side)
    inputs = processor(text=[prompt], images=[img], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    last = _last_token_index(inputs["attention_mask"])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        sup, _ = model(inputs, last, None, False)
    return float(sup[0].item())


@torch.inference_mode()
def score_image_pair(
    model,
    processor,
    question: str,
    query_image: Image.Image,
    candidate_image: Image.Image,
    options: dict | None = None,
    max_side: int | None = 512,
) -> float:
    """Score a two-image (Query, Candidate) pair (MRAG-Bench schema)."""
    device = next(model.parameters()).device
    content = build_image_pair_content(question, options=options)
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    imgs = [resize_max_side(query_image, max_side), resize_max_side(candidate_image, max_side)]
    inputs = processor(text=[prompt], images=imgs, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    last = _last_token_index(inputs["attention_mask"])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        sup, _ = model(inputs, last, None, False)
    return float(sup[0].item())


@torch.inference_mode()
def score_region(
    model,
    processor,
    question: str,
    image: Image.Image,
    boxes_xyxy: list[list[int]],
) -> dict:
    """Score an image crop/panel and localize evidence across indexed pixel [x1,y1,x2,y2] boxes."""
    device = next(model.parameters()).device
    rgb = image.convert("RGB")
    w, h = rgb.size
    units = [{"id": f"R{i+1}", "box_xyxy": b} for i, b in enumerate(boxes_xyxy)]
    candidate = {"units": units, "media": {"width": w, "height": h}}
    prefix, footer, _ = serialize_candidate(question, "document_region", candidate)
    content = [{"type": "text", "text": prefix}, {"type": "image"}, {"type": "text", "text": footer}]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = processor(text=[prompt], images=[rgb], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    last = _last_token_index(inputs["attention_mask"])
    marker_id = processor.tokenizer.convert_tokens_to_ids(MARKER)
    positions = (inputs["input_ids"][0] == marker_id).nonzero().reshape(1, -1)
    if positions.shape[1] != len(units):
        raise ValueError(f"Expected {len(units)} marker tokens, found {positions.shape[1]}")
    with torch.autocast(device.type, dtype=torch.bfloat16):
        sup, cite = model(inputs, last, positions, True)
    logits = cite.flatten().float().tolist()
    probs = torch.sigmoid(cite.flatten().float()).tolist()
    return {
        "support_logit": float(sup[0].item()),
        "support_prob": float(torch.sigmoid(sup[0].float()).item()),
        "region_logits": logits,
        "region_probs": probs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None, help="Package directory (defaults to package root)")
    parser.add_argument("--mode", choices=("page", "image", "pair", "region"), required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--images", "--pages", dest="images", nargs="+", required=True, help="Candidate image or page paths")
    parser.add_argument("--query-image", default=None, help="Query image path (required for --mode pair)")
    parser.add_argument("--options", default=None, help='JSON dict of choices for --mode pair (e.g. \'{"A":"...","B":"..."}\')')
    parser.add_argument("--boxes", default=None, help="JSON list of [x1,y1,x2,y2] pixel boxes for --mode region")
    parser.add_argument("--max-side", type=int, default=None, help="Max image side (defaults: 1536 page, 512 pair, raw image/region)")
    parser.add_argument("--tau", type=float, default=0.0, help="Zero-threshold abstention cutoff (default: 0.0)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, processor = load(args.model_dir, device=args.device)
    if args.mode == "page":
        ms = 1536 if args.max_side is None else args.max_side
        imgs = [Image.open(p).convert("RGB") for p in args.images]
        logits = score_pages(model, processor, args.question, imgs, max_side=ms)
        ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
        out = {
            "mode": "page",
            "max_side": ms,
            "logits": logits,
            "ranked_pages": ranked,
            "top2_reader_pages": ranked[:2],
        }
    elif args.mode == "image":
        logits = [score_candidate(model, processor, args.question, Image.open(p).convert("RGB"), max_side=args.max_side) for p in args.images]
        ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
        out = {
            "mode": "image",
            "logits": logits,
            "ranked_indices": ranked,
            "kept_above_tau": [i for i in ranked if logits[i] >= args.tau],
        }
    elif args.mode == "pair":
        if args.query_image is None:
            parser.error("--query-image is required for --mode pair")
        ms = 512 if args.max_side is None else args.max_side
        opts = json.loads(args.options) if args.options else None
        q_img = Image.open(args.query_image).convert("RGB")
        logits = [
            score_image_pair(model, processor, args.question, q_img, Image.open(p).convert("RGB"), options=opts, max_side=ms)
            for p in args.images
        ]
        ranked = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
        out = {
            "mode": "pair",
            "tau": args.tau,
            "logits": logits,
            "ranked_indices": ranked,
            "cand_filter_top3": [i for i in ranked if logits[i] >= args.tau][:3],
            "abstain": max(logits) < args.tau,
        }
    else:
        if args.boxes is None or len(args.images) != 1:
            parser.error("--mode region requires exactly one image and --boxes")
        boxes = json.loads(args.boxes)
        res = score_region(model, processor, args.question, Image.open(args.images[0]).convert("RGB"), boxes)
        res["mode"] = "region"
        res["selected_gamma_050"] = [i for i, p in enumerate(res["region_probs"]) if p >= 0.50]
        res["selected_gamma_025"] = [i for i, p in enumerate(res["region_probs"]) if p >= 0.25]
        out = res

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
