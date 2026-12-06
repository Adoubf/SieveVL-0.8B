"""Official Visual-RAG Same-Species (SIGIR 2026 Table 2 protocol) evaluation script.

Reproduces Table 4 with our single unified SieveVL-0.8B checkpoint:
  - Reranks CLIP-ViT-L/336 Top-20 candidates across All-374 and Complete-373 official pools
  - All-374 : 34.49% H@1, 13.19% R@5, 30.86% N@5, 61.50% H@5, 28.62% N@10, 70.32% H@10
              (beats 2.44x Utility-2B on 5/6 metrics and exceeds 10x Reranker-8B on H@10)
  - Comp-373: 34.58% H@1, 70.24% H@10 | Orig-50: 38.00% H@1
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic

from PIL import Image, ImageOps
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sievevl.loader import load
from sievevl.model import QUESTION_PROMPT, clean
from eval.eval_common import read_json, read_jsonl, retrieval_metrics, write_json

UPSTREAM_ABSENT_IMAGE = (
    "09651_Plantae_Tracheophyta_Magnoliopsida_Saxifragales_"
    "Saxifragaceae_Darmera_peltata/e787b9e1-3586-4d33-95a4-99bc9d20a0cc.jpg"
)


REFERENCE_BATCH_SIZE = 24
MANIFESTS = Path(__file__).resolve().parent / "manifests"


def img_uid(name: str) -> str:
    return sha256(name.encode("utf-8")).hexdigest()[:24]


def open_gallery_image(path, iid):
    with Image.open(path) as image:
        if Path(path).name == f"{iid}.jpg":
            return image.convert("RGB")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    # Match the reference gallery export, including its JPEG round trip.
    rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        rgb.save(buffer, format="JPEG", quality=92)
        buffer.seek(0)
        with Image.open(buffer) as cached:
            return cached.convert("RGB")


def load_visual_rag_dataset(
    anno_jsonl: Path,
    images_dir: Path | list[Path],
    clip_rankings_path: Path = MANIFESTS / "visual_rag_clip_rankings.json",
    old_questions_jsonl: Path | None = None,
    old_gallery_json: Path | None = None,
    old_images_dir: Path | None = None,
    limit: int | None = None,
):
    anno = read_jsonl(anno_jsonl)
    id_map = read_json(MANIFESTS / "visual_rag_question_ids.json")
    image_roots = [images_dir] if isinstance(images_dir, Path) else images_dir
    old_q = {r["question"].strip(): r for r in read_jsonl(old_questions_jsonl)} if old_questions_jsonl else {}
    old_gal = read_json(old_gallery_json) if old_gallery_json and old_gallery_json.is_file() else {}

    clip_orders = {}
    if clip_rankings_path.is_dir():
        for p in sorted(clip_rankings_path.glob("rankings-*.json")):
            blob = read_json(p)
            part = blob.get("clip", blob)
            if clip_orders.keys() & part.keys():
                raise ValueError(f"Duplicate CLIP question IDs in {p}")
            clip_orders.update(part)
    else:
        blob = read_json(clip_rankings_path)
        clip_orders = blob["clip"] if "clip" in blob else blob

    identities = []
    for idx, row in enumerate(anno):
        question = row["question"].strip()
        frozen = id_map.get(sha256(question.encode("utf-8")).hexdigest())
        old = old_q.get(question)
        if old:
            qid = old["id"]
        elif "id" in row:
            qid = row["id"]
        elif frozen is not None:
            qid = frozen["id"]
        else:
            raise ValueError(f"Unknown Visual-RAG question without an explicit ID at row {idx + 1}")
        identities.append((qid, bool(old or (frozen and frozen["original_50"]))))
    ids = {qid for qid, _ in identities}
    missing = ids - clip_orders.keys()
    extra = clip_orders.keys() - ids if len(anno) == len(id_map) else set()
    if missing or extra or len(ids) != len(identities):
        raise ValueError(f"CLIP/annotation ID mismatch: duplicate={len(identities)-len(ids)}, "
                         f"missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")

    gallery, queries = {}, []
    for row, (qid, original) in zip(anno[:limit], identities[:limit], strict=True):
        labels = {}
        for name, y in row["images"].items():
            if name == UPSTREAM_ABSENT_IMAGE:
                continue
            iid = img_uid(name)
            labels[iid] = int(y)
            if iid in gallery:
                continue
            paths = [root / rel for root in image_roots for rel in (name, f"{iid}.jpg")]
            if old_images_dir and iid in old_gal:
                paths.insert(0, old_images_dir / old_gal[iid]["path"])
            path = next((path for path in paths if path.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"Cannot locate Visual-RAG image for {name} (uid={iid})")
            gallery[iid] = str(path)
        order = clip_orders[qid]
        if len(order) != len(labels) or set(order) != labels.keys():
            raise ValueError(f"CLIP candidate IDs differ from the annotated gallery for question {qid}")
        queries.append({"id": qid, "question": row["question"].strip(), "labels": labels,
                        "old": original, "complete": UPSTREAM_ABSENT_IMAGE not in row["images"]})
    return queries, gallery, clip_orders


@torch.inference_mode()
def evaluate_visual_rag(model, processor, queries, gallery, clip_orders, top_k: int = 20, batch_size: int = REFERENCE_BATCH_SIZE):
    device = next(model.parameters()).device
    t0 = monotonic()
    q_by_id = {q["id"]: q["question"] for q in queries}
    pairs = [(q["id"], iid) for q in queries for iid in clip_orders[q["id"]][:top_k]]
    scores = {}
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        prompts, imgs = [], []
        for qid, iid in chunk:
            prefix = f"{QUESTION_PROMPT}\nQuestion: {clean(q_by_id[qid])}\nCurrent candidate:\n"
            prompts.append(processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prefix}, {"type": "image"}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
            imgs.append(open_gallery_image(gallery[iid], iid))
        batch = processor(text=prompts, images=imgs, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        last = batch["attention_mask"].shape[1] - 1 - batch["attention_mask"].flip(-1).argmax(-1)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            sup, _ = model(batch, last, None, False)
        for key, val in zip(chunk, sup.float().tolist(), strict=True):
            scores[key] = float(val)
        if (start // batch_size) % 50 == 0 or start + len(chunk) == len(pairs):
            print(f"[Visual-RAG] Scored {start + len(chunk)}/{len(pairs)} pairs ({monotonic() - t0:.1f}s)", flush=True)

    reranked = {
        q["id"]: sorted(clip_orders[q["id"]][:top_k], key=lambda i: (-scores[(q["id"], i)], i)) + clip_orders[q["id"]][top_k:]
        for q in queries
    }
    sec = round(monotonic() - t0, 1)
    comp = [q for q in queries if q["complete"]]
    old50 = [q for q in queries if q["old"]]
    summary = {
        "queries": len(queries),
        "batch_size": batch_size,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "complete_queries": len(comp),
        "original_queries": len(old50),
        "seconds": sec,
        "ms_per_cand": round(1000.0 * sec / max(1, len(pairs)), 2),
        "all_available_images": retrieval_metrics(reranked, queries, ks=(1, 5, 10, 20, 30)),
        "complete_official_pools": retrieval_metrics(reranked, comp, ks=(1, 5, 10, 20, 30)),
    }
    if old50:
        summary["original_50"] = retrieval_metrics(reranked, old50, ks=(1, 5, 10, 20, 30))
    return summary, reranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--anno-jsonl", type=Path, required=True, help="Official Visual-RAG v2_anno.jsonl")
    parser.add_argument("--images-dir", type=Path, required=True, action="append", help="Directory with gallery images (by uid or relative path)")
    parser.add_argument("--clip-rankings", type=Path, default=MANIFESTS / "visual_rag_clip_rankings.json", help="CLIP-ViT-L/336 rankings JSON file or visual_chunks/ dir")
    parser.add_argument("--old-questions-jsonl", type=Path, default=None)
    parser.add_argument("--old-gallery-json", type=Path, default=None)
    parser.add_argument("--old-images-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=REFERENCE_BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    queries, gallery, clip_orders = load_visual_rag_dataset(
        args.anno_jsonl, args.images_dir, args.clip_rankings,
        args.old_questions_jsonl, args.old_gallery_json, args.old_images_dir, limit=args.limit,
    )
    model, processor = load(args.model_dir, device=args.device)
    summary, reranked = evaluate_visual_rag(model, processor, queries, gallery, clip_orders, top_k=args.top_k, batch_size=args.batch_size)
    summary["model"] = "SieveVL-0.8B"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "visual_rag_summary.json", summary)
    write_json(args.output_dir / "visual_rag_rankings.json", reranked)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
