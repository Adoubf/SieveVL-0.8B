"""Official FUNSD (ICDAR 2019) zero-shot English full-page 6-strip localization & pruning evaluator.

Reproduces Table 6 Panel A & Fig. 6 with our single unified SieveVL-0.8B checkpoint:
  - Evaluates 42 official FUNSD test pages (84 unambiguous 1-to-1 key-value questions)
  - Layout-agnostic 6 horizontal strips (30% overlap) -> support head picks winning band ->
    bilinear pointer localizes tight evidence boxes (pad32, gamma=0.25)
  - Optional frozen 27B reader evaluation for Tight Crop, Band Crop, and Self-Verifying Cascade
  - Paper targets (single unified SieveVL-0.8B, zero English form training data):
      Localization : 95.24% Band@1, 0.6336 citF1
      Cascade 27B  : 0.8775 ANLS, 59.52% EM, 0.00% abstention, 90.2 img tok (-88.0% vs. Full-Page)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic
import zipfile

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sievevl.loader import load
from sievevl.score import score_region
from eval.eval_common import (
    READER_INST_EN,
    anls_single,
    box_valid,
    call_openai_reader,
    encode_image_b64,
    image_token_sum,
    image_token_mean,
    rounded_tokens,
    is_abstain_en,
    make_horizontal_strips_eval,
    norm_en,
    read_jsonl,
    tight_crop,
    write_json,
)


def load_funsd_pages(funsd_zip: Path, cases_jsonl: Path | None, limit: int | None = None) -> list[dict]:
    """Load FUNSD test pages and gold 1-to-1 key-value questions directly from official FUNSD.zip."""
    records = []
    with zipfile.ZipFile(funsd_zip) as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and not Path(n).name.startswith("._")]
        if cases_jsonl and cases_jsonl.is_file():
            funsd_cases = read_jsonl(cases_jsonl)
            for c in funsd_cases:
                stem = c["id"]
                anno_name = next(n for n in names if n.endswith(f"testing_data/annotations/{stem}.json"))
                img_name = next(n for n in names if n.endswith(f"testing_data/images/{stem}.png"))
                d = json.loads(zf.read(anno_name))
                with Image.open(BytesIO(zf.read(img_name))) as im:
                    rgb = im.convert("RGB")
                w, h = rgb.size
                ents = [e for e in d["form"] if box_valid(e["box"], w, h)]
                bands = make_horizontal_strips_eval(ents, w, h, n_strips=6, overlap=0.30)
                bx0, by0 = c["crop_xyxy"][0], c["crop_xyxy"][1]
                ubox = {u["id"]: u["box_xyxy"] for u in c["units"]}
                fields = []
                for f in c["fields"]:
                    gboxes = [[ubox[uid][0] + bx0, ubox[uid][1] + by0, ubox[uid][2] + bx0, ubox[uid][3] + by0] for uid in f["evidence_ids"]]
                    fields.append({"id": f["id"], "question": f["question"], "answer": f["answer"], "gold_page_boxes": gboxes})
                records.append({"id": stem, "image": rgb, "size": (w, h), "bands": bands, "fields": fields})
                if limit is not None and len(records) >= limit:
                    break
        else:
            # Deterministic standalone extraction of 1-to-1 linked question->answer pairs from FUNSD testing_data
            anno_names = sorted(n for n in names if "testing_data/annotations/" in n and n.endswith(".json"))
            for anno_name in anno_names:
                stem = Path(anno_name).stem
                img_name = next(n for n in names if n.endswith(f"testing_data/images/{stem}.png"))
                d = json.loads(zf.read(anno_name))
                with Image.open(BytesIO(zf.read(img_name))) as im:
                    rgb = im.convert("RGB")
                w, h = rgb.size
                ents = [e for e in d["form"] if box_valid(e["box"], w, h)]
                by_id = {e["id"]: e for e in ents}
                q_links = {}
                a_in = {}
                for e in ents:
                    for src, dst in e.get("linking", []):
                        if src in by_id and dst in by_id and by_id[src]["label"] == "question" and by_id[dst]["label"] == "answer":
                            q_links.setdefault(src, set()).add(dst)
                            a_in.setdefault(dst, set()).add(src)
                pairs = []
                for qid, aids in sorted(q_links.items()):
                    if len(aids) == 1:
                        aid = next(iter(aids))
                        if len(a_in.get(aid, set())) == 1:
                            qtxt = by_id[qid]["text"].strip()
                            atxt = by_id[aid]["text"].strip()
                            if qtxt and atxt:
                                pairs.append((by_id[qid], by_id[aid]))
                if len(pairs) < 2:
                    continue
                bands = make_horizontal_strips_eval(ents, w, h, n_strips=6, overlap=0.30)
                fields = []
                for idx, (qe, ae) in enumerate(pairs[:2]):
                    fields.append({
                        "id": f"{stem}-{idx}",
                        "question": f'What is the value for "{qe["text"].strip()}"?',
                        "answer": ae["text"].strip(),
                        "gold_page_boxes": [qe["box"], ae["box"]],
                    })
                records.append({"id": stem, "image": rgb, "size": (w, h), "bands": bands, "fields": fields})
                if limit is not None and len(records) >= limit:
                    break
    return records


@torch.inference_mode()
def evaluate_funsd_localization(model, processor, page_records: list[dict]) -> tuple[dict, dict]:
    t0 = monotonic()
    preds = {}
    band_hit1 = exact50 = tp50 = npred50 = ngold = 0
    exact25 = tp25 = npred25 = 0
    for pr in page_records:
        full_img = pr["image"]
        for f in pr["fields"]:
            gold_set = {tuple(b) for b in f["gold_page_boxes"]}
            band_scores, band_probs = [], []
            for cb, vis in pr["bands"]:
                crop_img = full_img.crop(cb)
                rel_boxes = [[e["box"][0] - cb[0], e["box"][1] - cb[1], e["box"][2] - cb[0], e["box"][3] - cb[1]] for e in vis]
                res = score_region(model, processor, f["question"], crop_img, rel_boxes)
                band_scores.append(res["support_logit"])
                band_probs.append(res["region_probs"])

            best_bi = max(range(len(band_scores)), key=lambda bi: band_scores[bi])
            win_cb, win_vis = pr["bands"][best_bi]
            probs = band_probs[best_bi]
            win_all = {tuple(e["box"]) for e in win_vis}
            band_hit1 += int(gold_set.issubset(win_all))

            b50 = [win_vis[k]["box"] for k, p in enumerate(probs) if p >= 0.50]
            if not b50:
                b50 = [win_vis[k]["box"] for k in sorted(range(len(probs)), key=lambda k: -probs[k])[:2]]
            b25 = [win_vis[k]["box"] for k, p in enumerate(probs) if p >= 0.25]
            if not b25:
                b25 = [win_vis[k]["box"] for k in sorted(range(len(probs)), key=lambda k: -probs[k])[:2]]

            p50_set, p25_set = {tuple(b) for b in b50}, {tuple(b) for b in b25}
            exact50 += int(p50_set == gold_set)
            tp50 += len(p50_set & gold_set); npred50 += len(p50_set); ngold += len(gold_set)
            exact25 += int(p25_set == gold_set)
            tp25 += len(p25_set & gold_set); npred25 += len(p25_set)

            preds[f["id"]] = {
                "band_idx": best_bi,
                "band_scores": [round(x, 4) for x in band_scores],
                "band_box": win_cb,
                "unit_boxes": [e["box"] for e in win_vis],
                "unit_probs": [round(p, 4) for p in probs],
                "max_unit_prob": round(max(probs) if probs else 0.0, 4),
            }
    nq = len(preds)
    metrics = {
        "pages": len(page_records),
        "questions": nq,
        "band_hit1_pct": round(100.0 * band_hit1 / max(1, nq), 2),
        "band_hit1_count": band_hit1,
        "tight_exact_050": round(exact50 / max(1, nq), 4),
        "tight_cit_f1_050": round(2 * tp50 / max(1, npred50 + ngold), 4),
        "tight_exact_025": round(exact25 / max(1, nq), 4),
        "tight_cit_f1_025": round(2 * tp25 / max(1, npred25 + ngold), 4),
        "seconds": round(monotonic() - t0, 1),
    }
    return preds, metrics


def run_funsd_27b_cascade(page_records, preds, api_base, api_key, reader_model, workers):
    def call_img(img, q, ans):
        mime, b64 = encode_image_b64(img, fmt="PNG")
        res = call_openai_reader(api_base, api_key, reader_model, [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": f"{q}\n{READER_INST_EN}"},
        ], max_tokens=48)
        pred = res["raw_output"]
        ab = int(is_abstain_en(pred))
        return {
            "prediction": pred,
            "abstained": ab,
            "anls": 0.0 if ab else round(anls_single(pred, [ans]), 4),
            "em": int(norm_en(pred) == norm_en(ans)),
            "image_tokens": res["image_tokens"],
        }

    def eval_field(pr, f):
        p = preds[f["id"]]
        uboxes, uprobs = p["unit_boxes"], p["unit_probs"]
        b25 = [uboxes[i] for i, prb in enumerate(uprobs) if prb >= 0.25] or [
            uboxes[i] for i in sorted(range(len(uprobs)), key=lambda i: -uprobs[i])[:2]
        ]
        tight_res = call_img(tight_crop(pr["image"], b25, pad=32), f["question"], f["answer"])
        if tight_res["abstained"]:
            band_res = call_img(tight_crop(pr["image"], [p["band_box"]], pad=32), f["question"], f["answer"])
            casc = dict(band_res)
            casc["image_tokens"] = image_token_sum(tight_res["image_tokens"], band_res["image_tokens"])
            casc["fallback"] = 1
        else:
            casc = dict(tight_res)
            casc["fallback"] = 0
        return {"id": f["id"], "tight": tight_res, "cascade": casc}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_field, pr, f) for pr in page_records for f in pr["fields"]]
        for fut in as_completed(futs):
            rows.append(fut.result())

    return {
        "tight_pad32": {
            "anls": round(mean(r["tight"]["anls"] for r in rows), 4),
            "em_pct": round(100.0 * mean(r["tight"]["em"] for r in rows), 2),
            "abstain_pct": round(100.0 * mean(r["tight"]["abstained"] for r in rows), 2),
            "mean_image_tokens": rounded_tokens(image_token_mean(r["tight"]["image_tokens"] for r in rows)),
        },
        "self_verifying_cascade": {
            "anls": round(mean(r["cascade"]["anls"] for r in rows), 4),
            "em_pct": round(100.0 * mean(r["cascade"]["em"] for r in rows), 2),
            "fallbacks": sum(r["cascade"]["fallback"] for r in rows),
            "mean_image_tokens": rounded_tokens(image_token_mean(r["cascade"]["image_tokens"] for r in rows)),
        },
    }


DEFAULT_FUNSD_MANIFEST = Path(__file__).resolve().parent / "manifests" / "funsd_42pages_84q.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--funsd-zip", type=Path, required=True, help="Official FUNSD.zip archive")
    parser.add_argument(
        "--cases-jsonl",
        type=str,
        default=str(DEFAULT_FUNSD_MANIFEST) if DEFAULT_FUNSD_MANIFEST.is_file() else None,
        help="Frozen 42-page/84-Q Table 6A manifest JSONL (defaults to bundled eval/manifests/funsd_42pages_84q.jsonl; pass 'none' for heuristic extraction)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of pages for smoke tests")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reader-api-base", default=None)
    parser.add_argument("--reader-api-key", default="EMPTY")
    parser.add_argument("--reader-model", default="qwen3.8-27b-fp8")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = None
    if args.cases_jsonl and args.cases_jsonl.strip().lower() != "none":
        manifest_path = Path(args.cases_jsonl)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"FUNSD manifest not found: {manifest_path}")

    page_records = load_funsd_pages(args.funsd_zip, manifest_path, limit=args.limit)
    n_fields = sum(len(pr["fields"]) for pr in page_records)
    src_desc = str(manifest_path) if manifest_path is not None else "standalone heuristic extraction"
    print(f"[FUNSD] Loaded {len(page_records)} pages / {n_fields} questions ({src_desc})", flush=True)
    model, processor = load(args.model_dir, device=args.device)
    preds, loc_metrics = evaluate_funsd_localization(model, processor, page_records)

    report = {"model": "SieveVL-0.8B", "localization": loc_metrics}
    if args.reader_api_base:
        report["reader_27b"] = run_funsd_27b_cascade(
            page_records, preds, args.reader_api_base, args.reader_api_key, args.reader_model, args.workers
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "funsd_preds.json", preds)
    write_json(args.output_dir / "funsd_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
