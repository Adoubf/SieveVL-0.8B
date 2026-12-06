"""Official MP-DocVQA (ICDAR RRC Challenge 17 Task 4) evaluation & submission script.

Reproduces Table 3 with our single unified SieveVL-0.8B checkpoint:
  - Panel A: Official hidden test (N=5,019, 25,630 pages) RRC JSON submission
             Global #1: 0.9165 ANLS, 87.05% standalone 0.873B Page Acc, 1.70 pages/Q (-66.7%)
  - Panel B: Controlled Val Multi-Page (N=238, 4-10 pages) page retrieval & frozen 27B ANLS
             1536 px: 81.51% Hit@1, 91.60% Hit@2, 0.8893 MRR;
             Ranked Top-2: 0.9069 ANLS, 84.87% EM (+4.80 pp vs. All-Pages);
             Cascade 1.06p: 0.8946 ANLS, 84.03% EM, 1,783.0 img tok (-62.1% tokens).

Input format (--cases):
  1) Official MP-DocVQA JSON ({"data": [{"questionId", "question", "page_ids", "answer_page_idx"?, "answers"?}]})
     paired with --images-dir containing <page_id>.jpg / .png
  2) Official Hugging Face MP-DocVQA parquet file or directory (lmms-lab/MP-DocVQA)
  3) Standardized JSONL where each row has {"id", "question", "page_paths" (or "pages"), "gold_page_idx"?, "answers"?}
"""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sievevl.loader import load
from sievevl.model import QUESTION_PROMPT, clean, resize_max_side
from eval.eval_common import (
    PROMPT_MP_ABSTAIN,
    PROMPT_MP_DIRECT,
    PROMPT_MP_RANKED_TOP2,
    anls_single,
    call_openai_reader,
    encode_image_b64,
    image_token_sum,
    image_token_mean,
    rounded_tokens,
    is_abstain_en,
    norm_en,
    read_json,
    read_jsonl,
    write_json,
)


def _resolve_page_path(images_dir: Path | None, page_id: str) -> Path:
    p = Path(page_id)
    if p.is_file():
        return p
    if images_dir is None:
        raise FileNotFoundError(f"Page image not found and --images-dir not provided: {page_id}")
    for cand in (images_dir / page_id, images_dir / f"{page_id}.jpg", images_dir / f"{page_id}.png"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Cannot resolve page_id={page_id} inside {images_dir}")


def _open_page_image(page_ref) -> Image.Image:
    if isinstance(page_ref, (bytes, bytearray)):
        with Image.open(BytesIO(page_ref)) as im:
            return im.convert("RGB")
    with Image.open(page_ref) as im:
        return im.convert("RGB")


def _parse_optional_page_idx(val) -> int | None:
    """Safely parse MP-DocVQA answer_page_idx across JSON ints, stringified ints, and hidden-test '[]'."""
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, (list, tuple)):
        return _parse_optional_page_idx(val[0]) if len(val) == 1 else None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "[]"}:
        return None
    if s.startswith("[") and s.endswith("]"):
        try:
            return _parse_optional_page_idx(ast.literal_eval(s))
        except (SyntaxError, ValueError):
            return None
    return int(s)


def _parse_optional_answers(val) -> list[str] | None:
    """Safely parse MP-DocVQA answers across Python lists, HF Parquet stringified lists, and hidden-test '[]'."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        out = [str(x) for x in val if x is not None]
        return out if out else None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "[]"}:
        return None
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                out = [str(x) for x in parsed if x is not None]
                return out if out else None
        except (SyntaxError, ValueError):
            pass
    return [s]


def _load_question_ids(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    blob = read_json(path)
    if isinstance(blob, dict) and "question_ids" in blob:
        blob = blob["question_ids"]
    return [str(x) for x in blob]


def load_mpdocvqa_parquet(
    parquet_path: Path,
    split_prefix: str = "val",
    limit: int | None = None,
    question_ids: list[str] | None = None,
) -> list[dict]:
    """Load directly from official Hugging Face MP-DocVQA parquet shards (lmms-lab/MP-DocVQA)."""
    import pyarrow.parquet as pq

    files = sorted(parquet_path.glob(f"{split_prefix}-*.parquet")) if parquet_path.is_dir() else [parquet_path]
    if not files:
        raise FileNotFoundError(f"No parquet files matching {split_prefix}-*.parquet in {parquet_path}")
    id_filter = set(question_ids) if question_ids is not None else None
    cases = []
    for pf_path in files:
        pf = pq.ParquetFile(pf_path)
        img_cols = [c for c in pf.schema_arrow.names if c.startswith("image_")]
        img_cols.sort(key=lambda c: int(c.split("_")[1]))
        needed_cols = ["questionId", "question", "answer_page_idx", "answers", *img_cols]
        needed_cols = [c for c in needed_cols if c in pf.schema_arrow.names]

        if id_filter is not None:
            qids_col = pf.read(columns=["questionId"]).column("questionId").to_pylist()
            match_idx = [i for i, q in enumerate(qids_col) if str(q) in id_filter]
            if not match_idx:
                continue
            rows_iter = pf.read(columns=needed_cols).take(match_idx).to_pylist()
        else:
            def _stream_rows(pfile=pf, cols=needed_cols):
                for batch in pfile.iter_batches(batch_size=32, columns=cols):
                    yield from batch.to_pylist()
            rows_iter = _stream_rows()

        for row in rows_iter:
            page_refs = []
            for col in img_cols:
                cell = row.get(col)
                if cell and cell.get("bytes"):
                    page_refs.append(cell["bytes"])
            if not page_refs:
                continue
            cases.append({
                "id": str(row["questionId"]),
                "question": row["question"],
                "page_paths": page_refs,
                "num_pages": len(page_refs),
                "gold_page_idx": _parse_optional_page_idx(row.get("answer_page_idx")),
                "answers": _parse_optional_answers(row.get("answers")),
            })
            if id_filter is None and limit is not None and len(cases) >= limit:
                return cases
    if question_ids is not None:
        rank = {qid: i for i, qid in enumerate(question_ids)}
        cases.sort(key=lambda c: rank.get(c["id"], len(rank)))
        if limit is not None:
            cases = cases[:limit]
    return cases


def load_mpdocvqa_cases(
    cases_path: Path,
    images_dir: Path | None,
    split_prefix: str = "val",
    limit: int | None = None,
    question_ids: list[str] | None = None,
) -> list[dict]:
    if cases_path.is_dir() or cases_path.suffix == ".parquet":
        return load_mpdocvqa_parquet(cases_path, split_prefix=split_prefix, limit=limit, question_ids=question_ids)
    if cases_path.suffix == ".jsonl":
        raw_rows = read_jsonl(cases_path)
    else:
        blob = read_json(cases_path)
        raw_rows = blob["data"] if isinstance(blob, dict) and "data" in blob else blob

    id_filter = set(question_ids) if question_ids is not None else None
    cases = []
    for row in raw_rows:
        cid = str(row.get("questionId", row.get("id")))
        if id_filter is not None and cid not in id_filter:
            continue
        if "page_paths" in row:
            paths = [_resolve_page_path(images_dir, p) for p in row["page_paths"]]
        elif "page_ids" in row:
            paths = [_resolve_page_path(images_dir, p) for p in row["page_ids"]]
        elif "pages" in row:
            paths = [_resolve_page_path(images_dir, p["path"] if isinstance(p, dict) else p) for p in row["pages"]]
        else:
            raise ValueError(f"Unsupported MP-DocVQA row schema keys: {list(row.keys())}")
        gold_idx = row.get("answer_page_idx", row.get("gold_page_idx"))
        cases.append({
            "id": cid,
            "question": row["question"],
            "page_paths": [str(p) for p in paths],
            "num_pages": len(paths),
            "gold_page_idx": _parse_optional_page_idx(gold_idx),
            "answers": _parse_optional_answers(row.get("answers")),
        })
        if id_filter is None and limit is not None and len(cases) >= limit:
            break
    if question_ids is not None:
        rank = {qid: i for i, qid in enumerate(question_ids)}
        cases.sort(key=lambda c: rank.get(c["id"], len(rank)))
        if limit is not None:
            cases = cases[:limit]
    return cases


@torch.inference_mode()
def score_all_pages(model, processor, cases: list[dict], max_side: int = 1536, batch_size: int = 4) -> tuple[dict, float]:
    device = next(model.parameters()).device
    t0 = monotonic()
    jobs = [(c, pi) for c in cases for pi in range(c["num_pages"])]
    scores = defaultdict(dict)
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        prompts, imgs = [], []
        for c, pi in chunk:
            prefix = f"{QUESTION_PROMPT}\nQuestion: {clean(c['question'])}\nDocument page {pi + 1} of {c['num_pages']}:\n"
            prompts.append(processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prefix}, {"type": "image"}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
            imgs.append(resize_max_side(_open_page_image(c["page_paths"][pi]), max_side))
        batch = processor(text=prompts, images=imgs, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        last = batch["attention_mask"].shape[1] - 1 - batch["attention_mask"].flip(-1).argmax(-1)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            sup, _ = model(batch, last, None, False)
        for (c, pi), val in zip(chunk, sup.float().tolist(), strict=True):
            scores[c["id"]][str(pi)] = float(val)
        if (start // batch_size) % 50 == 0 or start + len(chunk) == len(jobs):
            print(f"[MP-DocVQA] Scored {start + len(chunk)}/{len(jobs)} pages ({monotonic() - t0:.1f}s)", flush=True)
    return dict(scores), round(monotonic() - t0, 2)


def compute_page_retrieval_metrics(cases: list[dict], scores: dict) -> dict:
    labeled = [c for c in cases if c["gold_page_idx"] is not None]
    if not labeled:
        return {"questions": len(cases), "labeled_questions": 0}
    h1 = h2 = h3 = 0
    mrrs = []
    for c in labeled:
        sc = scores[c["id"]]
        ord_p = sorted(range(c["num_pages"]), key=lambda i: (-sc[str(i)], i))
        g = c["gold_page_idx"]
        rank = ord_p.index(g) + 1
        h1 += int(rank == 1)
        h2 += int(rank <= 2)
        h3 += int(rank <= 3)
        mrrs.append(1.0 / rank)
    n = len(labeled)
    return {
        "questions": n,
        "hit1_pct": round(100.0 * h1 / n, 2),
        "hit2_pct": round(100.0 * h2 / n, 2),
        "hit3_pct": round(100.0 * h3 / n, 2),
        "mrr": round(mean(mrrs), 4),
        "hit1_count": h1,
        "hit2_count": h2,
        "hit3_count": h3,
    }


def run_27b_reader(
    cases: list[dict],
    scores: dict,
    policy: str,
    api_base: str,
    api_key: str,
    reader_model: str,
    reader_max_side: int,
    workers: int,
) -> tuple[list[dict], dict]:
    def call_pages(c, p_indices, prompt_tpl):
        content = [{"type": "text", "text": prompt_tpl.format(q=c["question"])}]
        for pi in p_indices:
            mime, b64 = encode_image_b64(resize_max_side(_open_page_image(c["page_paths"][pi]), reader_max_side), fmt="JPEG", quality=95)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        return call_openai_reader(api_base, api_key, reader_model, content, max_tokens=64)

    def eval_one(c):
        sc = scores[c["id"]]
        ord_p = sorted(range(c["num_pages"]), key=lambda i: (-sc[str(i)], i))
        # Official RRC answer_page is strictly the isolated 0.873B Top-1 prediction
        ans_page = ord_p[0]
        if policy == "ranked_top2":
            p_sel = ord_p[:2]
            if len(p_sel) == 1:
                res = call_pages(c, p_sel, PROMPT_MP_DIRECT)
                pred, toks, pages_read = res["raw_output"], res["image_tokens"], 1
            else:
                res = call_pages(c, p_sel, PROMPT_MP_RANKED_TOP2)
                pred, toks, pages_read = res["raw_output"], res["image_tokens"], len(p_sel)
                if not pred.strip():
                    r_fb = call_pages(c, [ord_p[0]], PROMPT_MP_DIRECT)
                    pred = r_fb["raw_output"]
                    toks = image_token_sum(toks, r_fb["image_tokens"])
                    pages_read += 1
        elif policy == "cascade":
            r1 = call_pages(c, [ord_p[0]], PROMPT_MP_ABSTAIN)
            toks, pages_read = r1["image_tokens"], 1
            if not is_abstain_en(r1["raw_output"]) or c["num_pages"] == 1:
                pred = r1["raw_output"]
            else:
                r2 = call_pages(c, [ord_p[1]], PROMPT_MP_ABSTAIN)
                toks = image_token_sum(toks, r2["image_tokens"])
                pages_read += 1
                if not is_abstain_en(r2["raw_output"]):
                    pred = r2["raw_output"]
                else:
                    r_fb = call_pages(c, [ord_p[0]], PROMPT_MP_DIRECT)
                    toks = image_token_sum(toks, r_fb["image_tokens"])
                    pages_read += 1
                    pred = r_fb["raw_output"]
        else:
            raise ValueError(f"Unknown reader policy: {policy}")

        rec = {
            "questionId": int(c["id"]) if c["id"].isdigit() else c["id"],
            "answer": pred,
            "answer_page": int(ans_page),
            "pages_read": pages_read,
            "image_tokens": toks,
        }
        if c["answers"]:
            rec["anls"] = round(anls_single(pred, c["answers"]), 4)
            rec["em"] = int(any(norm_en(pred) == norm_en(g) for g in c["answers"]))
        return rec

    records = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(eval_one, c) for c in cases]):
            records.append(fut.result())

    by_id = {str(r["questionId"]): r for r in records}
    ordered_recs = [by_id[c["id"]] for c in cases]
    summary = {
        "policy": policy,
        "reader_max_side": reader_max_side,
        "mean_pages_read": round(mean(r["pages_read"] for r in ordered_recs), 3),
        "mean_image_tokens": rounded_tokens(image_token_mean(r["image_tokens"] for r in ordered_recs)),
    }
    scored = [r for r in ordered_recs if "anls" in r]
    if scored:
        summary["anls"] = round(mean(r["anls"] for r in scored), 4)
        summary["em_pct"] = round(100.0 * mean(r["em"] for r in scored), 2)
    return ordered_recs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--cases", type=Path, required=True, help="MP-DocVQA official JSON, JSONL, parquet file, or parquet directory")
    parser.add_argument("--split-prefix", default="val", help="Parquet filename prefix when --cases is a directory (val or test)")
    parser.add_argument("--images-dir", type=Path, default=None, help="Directory containing page images (for JSON/JSONL)")
    parser.add_argument(
        "--question-ids",
        type=Path,
        default=None,
        help="Optional JSON list of questionIds to evaluate (e.g., eval/manifests/mpdocvqa_val238_ids.json for Table 3B)",
    )
    parser.add_argument("--max-side", type=int, default=1536, help="Page selector scoring resolution (1536 or 1280)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Optional subset limit for smoke tests")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reader-api-base", default=None, help="OpenAI-compatible 27B reader endpoint (omit to skip reader)")
    parser.add_argument("--reader-api-key", default="EMPTY")
    parser.add_argument("--reader-model", default="qwen3.8-27b-fp8")
    parser.add_argument("--reader-policy", choices=["ranked_top2", "cascade"], default="ranked_top2")
    parser.add_argument("--reader-max-side", type=int, default=1536)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    qids = _load_question_ids(args.question_ids)
    cases = load_mpdocvqa_cases(
        args.cases,
        args.images_dir,
        split_prefix=args.split_prefix,
        limit=args.limit,
        question_ids=qids,
    )
    model, processor = load(args.model_dir, device=args.device)
    scores, elapsed = score_all_pages(model, processor, cases, max_side=args.max_side, batch_size=args.batch_size)
    ret_metrics = compute_page_retrieval_metrics(cases, scores)
    ret_metrics["score_seconds"] = elapsed
    ret_metrics["max_side"] = args.max_side

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "mpdocvqa_page_scores.json", scores)
    report = {"model": "SieveVL-0.8B", "retrieval": ret_metrics}

    if args.reader_api_base:
        recs, r_sum = run_27b_reader(
            cases, scores, args.reader_policy, args.reader_api_base,
            args.reader_api_key, args.reader_model, args.reader_max_side, args.workers,
        )
        rrc_submission = [
            {"questionId": r["questionId"], "answer": r["answer"], "answer_page": r["answer_page"]}
            for r in recs
        ]
        write_json(args.output_dir / "rrc_submission.json", rrc_submission)
        write_json(args.output_dir / "reader_27b_records.json", recs)
        report["reader_27b"] = r_sum

    write_json(args.output_dir / "mpdocvqa_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
