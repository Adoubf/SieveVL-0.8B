"""Official XFUND-zh page-held-out form localization & pruning evaluator.

Reproduces Table 6 Panel B with our single unified SieveVL-0.8B checkpoint:
  - Evaluates 47 unseen Chinese XFUND pages (94 paired field questions)
  - Joint Exact Match, Citation F1, frozen Seen vs. Strictly Unseen prompt audit,
    and optional frozen 27B reader (pad32, gamma=0.25) ANLS & EM.
  - Paper targets (single unified SieveVL-0.8B):
      98.94% Joint Exact (93/94), 0.9973 citF1, 100.0% Seen (39/39),
      98.18% Unseen Exact (54/55, 0.9939 F1), 0.9645 ANLS, 95.74% EM, 86.0 img tok (-45.8%)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sievevl.loader import load
from sievevl.model import clean
from sievevl.score import score_region
from eval.eval_common import (
    ABSTAIN_ZH,
    READER_INST_ZH,
    anls_single,
    call_openai_reader,
    encode_image_b64,
    image_token_mean,
    rounded_tokens,
    token_savings_pct,
    norm_zh,
    read_json,
    read_jsonl,
    tight_crop,
    write_json,
)


GROUPS = Path(__file__).parent / "manifests/xfund_field_groups.json"


def field_groups(cases, seen_prompts=None):
    frozen = read_json(GROUPS) if seen_prompts is None else None
    groups = {}
    for case in cases:
        for field in case["fields"]:
            fid = field["id"]
            question = clean(field["question"])
            if fid in groups:
                raise ValueError(f"Duplicate XFUND field {fid}")
            if frozen is None:
                groups[fid] = "seen" if question in seen_prompts else "unseen"
            else:
                entry = frozen.get(fid)
                if entry is None or entry["question_sha256"] != sha256(question.encode("utf-8")).hexdigest():
                    raise ValueError(f"Unrecognized XFUND field {fid}. For a custom split supply --seen-prompts-json.")
                groups[fid] = entry["group"]
    return groups


def localization_metrics(preds):
    tp = total = exact = 0
    item_f1 = []
    for p in preds:
        out, gold = set(p["out50"]), set(p["gold"])
        matches, denom = len(out & gold), len(out) + len(gold)
        tp += matches
        total += denom
        exact += p["exact"]
        item_f1.append(2 * matches / denom if denom else 0.0)
    n = len(item_f1)
    return {"questions": n, "joint_exact_count": exact,
            "joint_exact_pct": round(100 * exact / n, 2) if n else None,
            "citation_f1_micro": round(2 * tp / total, 4) if total else None,
            "citation_f1_question_mean": round(mean(item_f1), 4) if n else None}


def summarize_localization(preds, groups):
    if preds.keys() != groups.keys():
        raise ValueError("XFUND prediction and group IDs differ")
    summary = localization_metrics(preds.values())
    summary["citation_f1"] = summary["citation_f1_micro"]
    summary["by_field_group"] = {}
    for name in ("seen", "unseen"):
        metrics = localization_metrics(preds[fid] for fid in preds if groups[fid] == name)
        summary["by_field_group"][name] = metrics
        n, correct, pct = metrics["questions"], metrics["joint_exact_count"], metrics["joint_exact_pct"]
        summary[name + "_exact"] = f"{correct}/{n} ({pct:.2f}%)" if n else "0/0"
    return summary


@torch.inference_mode()
def evaluate_xfund(model, processor, data_dir: Path, cases: list[dict], seen_prompts: set[str] | None = None):
    t0 = monotonic()
    preds = {}
    groups = field_groups(cases, seen_prompts)

    for c in cases:
        img_path = data_dir / c["media"]["path"]
        with Image.open(img_path) as im:
            panel = im.convert("RGB")
        unit_ids = [u["id"] for u in c["units"]]
        boxes = [u["box_xyxy"] for u in c["units"]]

        for f in c["fields"]:
            res = score_region(model, processor, f["question"], panel, boxes)
            sp = res["support_prob"]
            uprobs = dict(zip(unit_ids, res["region_probs"], strict=True))
            out50 = [u for u, p in uprobs.items() if p >= 0.50] if sp >= 0.50 else []
            out25 = [u for u, p in uprobs.items() if p >= 0.25] or [max(uprobs, key=uprobs.get)]
            gold = list(f["evidence_ids"])
            is_exact = int(sp >= 0.50 and set(out50) == set(gold))
            preds[f["id"]] = {
                "support_prob": round(sp, 4),
                "out50": out50,
                "out25": out25,
                "gold": gold,
                "exact": is_exact,
                "group": groups[f["id"]],
            }

    metrics = summarize_localization(preds, groups)
    metrics.update(pages=len(cases), seconds=round(monotonic() - t0, 1))
    return preds, metrics


def run_xfund_27b(data_dir: Path, cases: list[dict], preds: dict, api_base: str, api_key: str, reader_model: str, workers: int, measure_full_panel: bool = False) -> dict:
    jobs = []
    for c in cases:
        with Image.open(data_dir / c["media"]["path"]) as im:
            panel = im.convert("RGB")
        ubox = {u["id"]: u["box_xyxy"] for u in c["units"]}
        for f in c["fields"]:
            pboxes = [ubox[u] for u in preds[f["id"]]["out25"] if u in ubox]
            args = (f["id"], f["answer"], f"{f['question']}\n{READER_INST_ZH}")
            jobs.append(("crop", *args, tight_crop(panel, pboxes, pad=32)))
            if measure_full_panel:
                jobs.append(("full_panel", *args, panel))

    def call_one(arm, fid, ans, prompt, img):
        mime, b64 = encode_image_b64(img, fmt="PNG")
        res = call_openai_reader(api_base, api_key, reader_model, [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": prompt},
        ], max_tokens=48)
        pred = res["raw_output"]
        ab = int(ABSTAIN_ZH in pred)
        return {
            "id": fid,
            "arm": arm,
            "anls": 0.0 if ab else anls_single(pred, [ans], is_zh=True),
            "em": int(norm_zh(pred) == norm_zh(ans)),
            "abstained": ab,
            "image_tokens": res["image_tokens"],
        }

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(call_one, *j) for j in jobs]):
            recs.append(fut.result())

    full = {r["id"]: r["image_tokens"] for r in recs if r["arm"] == "full_panel"}
    recs = sorted((r for r in recs if r["arm"] == "crop"), key=lambda r: r["id"])
    mtok = image_token_mean(r["image_tokens"] for r in recs)
    baseline = image_token_mean(full.get(r["id"]) for r in recs)
    return {
        "anls": round(mean(r["anls"] for r in recs), 4),
        "em_pct": round(100.0 * mean(r["em"] for r in recs), 2),
        "abstain_pct": round(100.0 * mean(r["abstained"] for r in recs), 2),
        "mean_image_tokens": rounded_tokens(mtok),
        "mean_full_panel_image_tokens": rounded_tokens(baseline),
        "per_question_image_tokens": {r["id"]: {"crop": r["image_tokens"], "full_panel": full.get(r["id"])} for r in recs},
        "tok_red_vs_full_panel_pct": token_savings_pct(mtok, baseline),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, required=True, help="XFUND-zh panel directory containing cases.jsonl and images")
    parser.add_argument("--seen-prompts-json", type=Path, default=None, help="Override the frozen split for custom panels with a JSON list of training prompts")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of pages for smoke tests")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reader-api-base", default=None)
    parser.add_argument("--reader-api-key", default="EMPTY")
    parser.add_argument("--reader-model", default="qwen3.8-27b-fp8")
    parser.add_argument("--measure-full-panel", action="store_true", help="Also read the full panel for each question to measure paired token savings")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cases = read_jsonl(args.data_dir / "cases.jsonl")
    if args.limit is not None:
        cases = cases[:args.limit]
    seen_prompts = {clean(x) for x in read_json(args.seen_prompts_json)} if args.seen_prompts_json else None

    model, processor = load(args.model_dir, device=args.device)
    preds, loc = evaluate_xfund(model, processor, args.data_dir, cases, seen_prompts=seen_prompts)
    report = {"model": "SieveVL-0.8B", "scorer": loc}

    if args.reader_api_base:
        report["reader_27b_pad32_g25"] = run_xfund_27b(
            args.data_dir, cases, preds, args.reader_api_base, args.reader_api_key, args.reader_model, args.workers, args.measure_full_panel
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "xfund_preds.json", preds)
    write_json(args.output_dir / "xfund_summary.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
