"""Official MRAG-Bench (ICLR 2025, N=1,353) evaluation script.

Reproduces Table 5 & Fig. 3 / Fig. A.1 with our single unified SieveVL-0.8B checkpoint:
  - Exact two-image (Query + Candidate) scoring at max_side=512
  - Gold@1, Gold@3, MRR over 756 gold-in-pool queries
  - Empty-pool AUROC & AUPRC over all 1,353 pools
  - Optional frozen 27B reader evaluation: Top-3, Cand-Filter (tau=0), Pool-Abstain (tau=0),
    Query-Only, and 5-fold query-image-clustered CV threshold selection.
  - Paper targets (single unified SieveVL-0.8B):
      Retrieval : 65.48% G@1, 94.44% G@3, 0.7983 MRR, 0.7455 AUROC, 0.7878 AUPRC
      Top-3     : 57.06% All-1353 (63.49% Gold-756, 48.91% NoGold-597, 676.7 img tok)
      Filter τ=0: 57.13% All-1353 (63.10% Gold-756, 49.58% NoGold-597, 350.1 img tok, -48.3%)
"""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import mimetypes
from statistics import mean
import sys
from time import monotonic

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sievevl.loader import load
from sievevl.model import build_image_pair_content, format_mrag_question, resize_max_side
from eval.eval_common import (
    call_openai_reader, compute_auroc_auprc, image_token_mean, image_token_sum, read_json, read_jsonl,
    rounded_tokens, token_savings_pct, write_json,
)
from eval.score_mrag_official import automatic_choice, rescore, score_counts, system_choice


def _resolve_asset(data_dir: Path, assets: dict | None, key: str) -> Path:
    if assets and key in assets:
        p = data_dir / assets[key]["path"]
        if p.is_file():
            return p
    p = Path(key)
    if p.is_file():
        return p
    p2 = data_dir / key
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"Cannot resolve MRAG image key={key} in {data_dir}")


@torch.inference_mode()
def score_mrag(model, processor, data_dir: Path, cases: list[dict], assets: dict | None, max_side: int = 512, batch_size: int = 16):
    device = next(model.parameters()).device
    t0 = monotonic()
    jobs = [(c, i) for c in cases for i in range(len(c["pool"]))]
    raw = defaultdict(dict)
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        prompts, imgs = [], []
        for c, idx in chunk:
            content = build_image_pair_content(c["question"], options=c.get("options"))
            prompts.append(processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
            with Image.open(_resolve_asset(data_dir, assets, c["query"])) as qim:
                imgs.append(resize_max_side(qim, max_side))
            with Image.open(_resolve_asset(data_dir, assets, c["pool"][idx])) as cim:
                imgs.append(resize_max_side(cim, max_side))
        batch = processor(text=prompts, images=imgs, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        last = batch["attention_mask"].shape[1] - 1 - batch["attention_mask"].flip(-1).argmax(-1)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            sup, _ = model(batch, last, None, False)
        for (c, idx), val in zip(chunk, sup.float().tolist(), strict=True):
            raw[c["id"]][str(idx)] = float(val)
        if (start // batch_size) % 50 == 0 or start + len(chunk) == len(jobs):
            print(f"[MRAG-Bench] Scored {start + len(chunk)}/{len(jobs)} pairs ({monotonic() - t0:.1f}s)", flush=True)
    return dict(raw), round(monotonic() - t0, 1)


def compute_mrag_retrieval(cases: list[dict], labels: dict, raw: dict) -> dict:
    g1 = g3 = in_pool = 0
    mrrs, y_bin, max_s = [], [], []
    for c in cases:
        cid = c["id"]
        gset = set(labels[cid]["gold"])
        pool = c["pool"]
        has_g = int(any(p in gset for p in pool))
        y_bin.append(has_g)
        sc = raw[cid]
        max_s.append(max(sc.values()))
        ord_i = sorted(range(len(pool)), key=lambda i: (-sc[str(i)], i))
        ranked = [pool[i] for i in ord_i]
        if has_g:
            in_pool += 1
            if ranked[0] in gset:
                g1 += 1
            if any(x in gset for x in ranked[:3]):
                g3 += 1
            mrrs.append(next((1.0 / r for r, x in enumerate(ranked, 1) if x in gset), 0.0))
    auroc, auprc = compute_auroc_auprc(y_bin, max_s)
    return {
        "total_queries": len(cases),
        "gold_in_pool_queries": in_pool,
        "empty_pool_queries": len(cases) - in_pool,
        "gold_top1_count": g1,
        "gold_top1_pct": round(100.0 * g1 / max(1, in_pool), 2),
        "gold_top3_count": g3,
        "gold_top3_pct": round(100.0 * g3 / max(1, in_pool), 2),
        "mrr_gold_pool": round(mean(mrrs), 4) if mrrs else 0.0,
        "empty_pool_auroc": auroc,
        "empty_pool_auprc": auprc,
        "auprc_definition": "average precision at distinct max-logit thresholds; positive = gold in pool",
    }


def eval_reader_policies(
    data_dir: Path,
    cases: list[dict],
    labels: dict,
    assets: dict | None,
    raw: dict,
    api_base: str,
    api_key: str,
    reader_model: str,
    workers: int,
    tau: float = 0.0,
    output_dir: Path | None = None,
    official_eval_dir: Path | None = None,
) -> dict:
    def image_content(key):
        path = _resolve_asset(data_dir, assets, key)
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    def call_one(c, chosen: list[int]):
        q_text = format_mrag_question(c["question"], c.get("options"))
        content = [{"type": "text", "text": q_text + "\nQuery image:\n"}]
        content.append(image_content(c["query"]))
        for rank_i, idx in enumerate(chosen, 1):
            content.append({"type": "text", "text": f"\nRetrieved example {rank_i}:\n"})
            content.append(image_content(c["pool"][idx]))
        content.append({
            "type": "text",
            "text": "\nChoose the correct option for the query image. The retrieved examples, if any, may be irrelevant. Reply with only A, B, C, or D.",
        })
        tokens = []
        for budget in (512, 2048, 8192):
            res = call_openai_reader(api_base, api_key, reader_model, content, max_tokens=budget)
            tokens.append(res["image_tokens"])
            if res.get("finish_reason") != "length":
                break
        raw_text = res.get("raw_text", res["raw_output"])
        pred = system_choice(raw_text, c["options"])
        label = labels[c["id"]]
        return {"id": c["id"], "prompt": q_text, "scenario": label["scenario"],
                "output": pred, "raw_output": raw_text, "raw_auto_choice": automatic_choice(raw_text),
                "gt_choice": label["answer"], "correct": int(pred == label["answer"]),
                "finish_reason": res.get("finish_reason"), "image_tokens": image_token_sum(*tokens), "chosen": chosen}

    per_policy = {}
    for pol in ("query_only", "top3", "cand_filter_tau0"):
        jobs = []
        for c in cases:
            sc = raw[c["id"]]
            ord_i = sorted(range(len(c["pool"])), key=lambda i: (-sc[str(i)], i))
            if pol == "query_only":
                chosen = []
            elif pol == "top3":
                chosen = ord_i[:3]
            else:
                chosen = [i for i in ord_i[:3] if sc[str(i)] >= tau]
            jobs.append((c, chosen))
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(call_one, c, ch) for c, ch in jobs]):
                rows.append(fut.result())
        per_policy[pol] = {r["id"]: r for r in rows}
    return summarize_policies(cases, labels, raw, per_policy, tau, output_dir, official_eval_dir)


def summarize_policies(cases, labels, raw, per_policy, tau, output_dir=None, official_eval_dir=None):
    def audit_policy(name, rows):
        if output_dir is not None:
            write_json(output_dir / "predictions" / f"{name}.json", rows)
            if official_eval_dir is not None:
                return rescore(rows, official_eval_dir, output_dir / "official" / name)
        return {"system": score_counts(rows, [r["output"] for r in rows]),
                "raw_auto": score_counts(rows, [r["raw_auto_choice"] for r in rows])}

    policies = {}
    has_g = [bool(set(c["pool"]) & set(labels[c["id"]]["gold"])) for c in cases]
    for pol, by_id in per_policy.items():
        ordered = [by_id[c["id"]] for c in cases]
        g_rows = [r for r, hg in zip(ordered, has_g) if hg]
        ng_rows = [r for r, hg in zip(ordered, has_g) if not hg]
        policies[pol] = {
            "answer_audit": audit_policy(pol, ordered),
            "accuracy_pct": round(100.0 * mean(r["correct"] for r in ordered), 2),
            "gold_in_pool_pct": round(100.0 * mean(r["correct"] for r in g_rows), 2) if g_rows else 0.0,
            "no_gold_pct": round(100.0 * mean(r["correct"] for r in ng_rows), 2) if ng_rows else 0.0,
            "mean_image_tokens": rounded_tokens(image_token_mean(r["image_tokens"] for r in ordered)),
            "mean_k": round(mean(len(r["chosen"]) for r in ordered), 2),
        }

    # Pool-Abstain at tau=0 (fall back to Query-Only when max_logit < tau, else Top-3)
    qo_map = per_policy["query_only"]
    t3_map = per_policy["top3"]
    signals = {c["id"]: max(raw[c["id"]].values()) for c in cases}
    always_tok = image_token_mean(t3_map[c["id"]]["image_tokens"] for c in cases)
    for pol, by_id in per_policy.items():
        mtok = image_token_mean(r["image_tokens"] for r in by_id.values())
        policies[pol]["tok_red_vs_top3_pct"] = token_savings_pct(mtok, always_tok)

    def _summarize_switch(name, abstain_flags: dict[str, int]) -> dict:
        sel = [qo_map[c["id"]] if abstain_flags[c["id"]] else t3_map[c["id"]] for c in cases]
        g_sel = [r for r, hg in zip(sel, has_g) if hg]
        ng_sel = [r for r, hg in zip(sel, has_g) if not hg]
        mtok = image_token_mean(r["image_tokens"] for r in sel)
        return {
            "answer_audit": audit_policy(name, sel),
            "accuracy_pct": round(100.0 * mean(r["correct"] for r in sel), 2),
            "gold_in_pool_pct": round(100.0 * mean(r["correct"] for r in g_sel), 2) if g_sel else 0.0,
            "no_gold_pct": round(100.0 * mean(r["correct"] for r in ng_sel), 2) if ng_sel else 0.0,
            "abstain_rate_pct": round(100.0 * mean(abstain_flags[c["id"]] for c in cases), 2),
            "mean_image_tokens": rounded_tokens(mtok),
            "tok_red_vs_top3_pct": token_savings_pct(mtok, always_tok),
        }

    policies["pool_abstain_tau0"] = _summarize_switch("pool_abstain_tau0", {c["id"]: int(signals[c["id"]] < tau) for c in cases})

    # Exact leakage-free 5-fold query-image-clustered CV between Top-3 and Query-Only
    if len(cases) >= 5:
        q_fold = {q: int(sha256(f"mrag-cv5-20261125:{q}".encode()).hexdigest()[:8], 16) % 5 for q in sorted({c["query"] for c in cases})}
        case_fold = {c["id"]: q_fold[c["query"]] for c in cases}
        all_ids = [c["id"] for c in cases]
        oof_max, oof_sav, taus_max, taus_sav = {}, {}, [], []
        for fold in range(5):
            tr_ids = [cid for cid in all_ids if case_fold[cid] != fold]
            va_ids = [cid for cid in all_ids if case_fold[cid] == fold]
            if not tr_ids or not va_ids:
                continue
            tr_vals = sorted(set(signals[cid] for cid in tr_ids))
            cands = [-1e9] + [0.5 * (a + b) for a, b in zip(tr_vals[:-1], tr_vals[1:])] + [1e9]
            base_tr_acc = mean(t3_map[cid]["correct"] for cid in tr_ids)
            best_tau_m, best_km = -1e9, (-1.0, -1.0)
            best_tau_s, best_ks = -1e9, (-1.0, -1.0)
            for t in cands:
                acc = mean(qo_map[cid]["correct"] if signals[cid] < t else t3_map[cid]["correct"] for cid in tr_ids)
                abst = mean(int(signals[cid] < t) for cid in tr_ids)
                km = (round(acc, 6), abst)
                if km > best_km:
                    best_km, best_tau_m = km, t
                if acc >= base_tr_acc - 0.002:
                    ks = (abst, round(acc, 6))
                    if ks > best_ks:
                        best_ks, best_tau_s = ks, t
            taus_max.append(round(best_tau_m, 4))
            taus_sav.append(round(best_tau_s, 4))
            for cid in va_ids:
                oof_max[cid] = int(signals[cid] < best_tau_m)
                oof_sav[cid] = int(signals[cid] < best_tau_s)
        if len(oof_max) == len(all_ids):
            policies["cv5_max_accuracy"] = {**_summarize_switch("cv5_max_accuracy", oof_max), "fold_thresholds": taus_max}
            policies["cv5_token_saver"] = {**_summarize_switch("cv5_token_saver", oof_sav), "fold_thresholds": taus_sav}
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, required=True, help="MRAG-Bench directory containing cases.jsonl, labels.jsonl, assets.json")
    parser.add_argument("--max-side", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reader-api-base", default=None)
    parser.add_argument("--reader-api-key", default="EMPTY")
    parser.add_argument("--reader-model", default="qwen3.8-27b-fp8")
    parser.add_argument("--official-eval-dir", type=Path, help="Run pinned MRAG-Bench/eval/score.py on each policy")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    cases = read_jsonl(args.data_dir / "cases.jsonl")
    if args.limit is not None:
        cases = cases[:args.limit]
    labels = {r["id"]: r for r in read_jsonl(args.data_dir / "labels.jsonl")}
    assets_path = args.data_dir / "assets.json"
    assets = read_json(assets_path) if assets_path.is_file() else None

    model, processor = load(args.model_dir, device=args.device)
    raw, elapsed = score_mrag(model, processor, args.data_dir, cases, assets, max_side=args.max_side, batch_size=args.batch_size)
    ret = compute_mrag_retrieval(cases, labels, raw)
    ret["score_seconds"] = elapsed

    report = {"model": "SieveVL-0.8B", "retrieval": ret}
    if args.reader_api_base:
        report["reader_27b"] = eval_reader_policies(
            args.data_dir, cases, labels, assets, raw,
            args.reader_api_base, args.reader_api_key, args.reader_model, args.workers,
            output_dir=args.output_dir, official_eval_dir=args.official_eval_dir,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "mrag_raw_scores.json", raw)
    write_json(args.output_dir / "mrag_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
