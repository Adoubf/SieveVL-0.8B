"""Shared official metrics, cropping, strip tiling, and OpenAI-compatible 27B reader client."""

import base64
from collections import defaultdict
from io import BytesIO
import json
from math import log2
from pathlib import Path
import random
import re
from statistics import mean
from time import monotonic, sleep
import unicodedata
import urllib.request

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ABSTAIN_EN = "UNANSWERABLE"
ABSTAIN_ZH = "\u65e0\u6cd5\u5224\u65ad"

READER_INST_EN = (
    'Output only the exact text filled in for this field. '
    'If the field is missing or unreadable in the image, output only "UNANSWERABLE".'
)
READER_INST_ZH = (
    "\u53ea\u8f93\u51fa\u8be5\u5b57\u6bb5\u7684\u539f\u6587\u3002"
    "\u5982\u679c\u56fe\u4e2d\u6ca1\u6709\u8be5\u5b57\u6bb5\u6216\u770b\u4e0d\u6e05\uff0c"
    "\u53ea\u8f93\u51fa\u201c\u65e0\u6cd5\u5224\u65ad\u201d\u3002"
)

PROMPT_MP_RANKED_TOP2 = (
    "You are given two candidate pages from the same document ordered by relevance: "
    "Image 1 is the most likely page and Image 2 is a fallback page. "
    "Answer from Image 1 if it clearly contains the answer; use Image 2 only if Image 1 does not contain the answer. "
    "Reply with ONLY the exact short answer string (no explanation or full sentence).\n"
    "Question: {q}"
)

PROMPT_MP_ABSTAIN = (
    "Read this document page and answer the question directly. "
    "If the answer is clearly visible on this page, reply with ONLY the exact short answer string "
    "(no explanation or full sentence). "
    "If this page does NOT contain the answer to the question, reply with ONLY: UNANSWERABLE\n"
    "Question: {q}"
)

PROMPT_MP_DIRECT = (
    "Read the provided document page and answer the question directly. "
    "Reply with ONLY the exact short answer string (no explanation or full sentence).\n"
    "Question: {q}"
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_en(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    return re.sub(r"\s+", " ", s)


def norm_zh(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", str(s)).split())


def norm_key(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", str(s)).casefold() if c.isalnum())


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def anls_single(pred: str, golds: list[str], threshold: float = 0.5, is_zh: bool = False) -> float:
    """Official ICDAR DocVQA / MP-DocVQA ANLS metric."""
    fn = norm_zh if is_zh else norm_en
    p = fn(pred)
    best = 0.0
    for g in golds:
        gn = fn(g)
        if not p and not gn:
            sim = 1.0
        else:
            denom = max(len(p), len(gn))
            if denom == 0:
                sim = 1.0
            else:
                nl = levenshtein_distance(p, gn) / denom
                sim = 1.0 - nl if nl < threshold else 0.0
        if sim > best:
            best = sim
    return best


def compute_auroc_auprc(labels: list[int], scores: list[float]) -> tuple[float | None, float | None]:
    """Exact tie-aware AUROC and average-precision AUPRC without sklearn."""
    pairs = sorted(zip(scores, labels, strict=True), key=lambda x: -x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not pairs:
        return None, None
    if n_pos == 0 or n_neg == 0:
        return None, float(n_neg == 0)
    tp = fp = 0
    auroc_sum = 0.0
    ap_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        g_pos = sum(pairs[k][1] for k in range(i, j))
        g_neg = (j - i) - g_pos
        auroc_sum += g_neg * (tp + 0.5 * g_pos)
        tp += g_pos
        fp += g_neg
        ap_sum += g_pos * tp / (tp + fp)
        i = j
    return round(auroc_sum / (n_pos * n_neg), 4), round(ap_sum / n_pos, 4)


def retrieval_metrics(ranked_lists: dict[str, list[str]], questions: list[dict], ks=(1, 5, 10, 20, 30)) -> dict:
    """Official SIGIR 2026 Visual-RAG Same-Species Recall@K, NDCG@K, Hit@K."""
    out = {}
    for k in ks:
        recalls, ndcgs, hits, hit_counts = [], [], [], []
        for q in questions:
            qid = q["id"]
            pos = {iid for iid, y in q["labels"].items() if y == 1}
            if not pos:
                continue
            top = ranked_lists[qid][:k]
            rels = [1 if iid in pos else 0 for iid in top]
            hc = sum(rels)
            recalls.append(hc / len(pos))
            hits.append(1.0 if hc > 0 else 0.0)
            hit_counts.append(hc)
            dcg = sum(r / log2(i + 2) for i, r in enumerate(rels))
            ideal = sum(1.0 / log2(i + 2) for i in range(min(k, len(pos))))
            ndcgs.append(dcg / ideal if ideal > 0 else 0.0)
        out[f"@{k}"] = {
            "Recall": round(100.0 * mean(recalls), 2) if recalls else 0.0,
            "NDCG": round(100.0 * mean(ndcgs), 2) if ndcgs else 0.0,
            "Hit": round(100.0 * mean(hits), 2) if hits else 0.0,
            "HitCount": round(mean(hit_counts), 2) if hit_counts else 0.0,
        }
    return out


def box_valid(b: list[int], w: int, h: int) -> bool:
    return len(b) == 4 and 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h


def intersects(a: list[int], b: list[int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def union_boxes(boxes: list[list[int]]) -> list[int]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def make_horizontal_strips_eval(ents: list[dict], w: int, h: int, n_strips: int = 6, overlap: float = 0.30):
    """Layout-agnostic overlapping horizontal strips covering 100% of page entities."""
    step_h = h / (n_strips - overlap * (n_strips - 1))
    stride_h = step_h * (1.0 - overlap)
    bands = []
    seen = set()
    for k in range(n_strips):
        y1 = max(0, int(round(k * stride_h)))
        y2 = h if k == n_strips - 1 else min(h, int(round(y1 + step_h)))
        sub = [e for e in ents if y1 <= 0.5 * (e["box"][1] + e["box"][3]) <= y2]
        if not sub:
            continue
        u = union_boxes([e["box"] for e in sub])
        cb = [max(0, u[0] - 8), max(0, u[1] - 8), min(w, u[2] + 8), min(h, u[3] + 8)]
        vis = sorted([e for e in ents if intersects(cb, e["box"])], key=lambda e: (e["box"][1], e["box"][0], e["id"]))
        sig = tuple(e["id"] for e in vis)
        if sig in seen:
            continue
        seen.add(sig)
        cb = union_boxes([cb] + [e["box"] for e in vis])
        cb = [max(0, cb[0] - 4), max(0, cb[1] - 4), min(w, cb[2] + 4), min(h, cb[3] + 4)]
        bands.append((cb, vis))
    return bands


def tight_crop(img: Image.Image, boxes: list[list[int]], pad: int = 32) -> Image.Image:
    if not boxes:
        return img
    w, h = img.size
    x1 = max(0, min(b[0] for b in boxes) - pad)
    y1 = max(0, min(b[1] for b in boxes) - pad)
    x2 = min(w, max(b[2] for b in boxes) + pad)
    y2 = min(h, max(b[3] for b in boxes) + pad)
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


def encode_image_b64(img: Image.Image, fmt: str = "JPEG", quality: int = 95) -> tuple[str, str]:
    buf = BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    return mime, base64.b64encode(buf.getvalue()).decode("ascii")


def is_abstain_en(text: str) -> bool:
    t = text.strip().upper()
    return (not t) or t == ABSTAIN_EN or t.startswith(ABSTAIN_EN) or (ABSTAIN_EN in t and len(t) <= 32)


def image_token_sum(*counts):
    return sum(counts) if counts and all(x is not None for x in counts) else None


def image_token_mean(counts):
    values = list(counts)
    return mean(values) if values and all(x is not None for x in values) else None


def rounded_tokens(value):
    return round(value, 1) if value is not None else None


def token_savings_pct(value, baseline):
    if value is None or baseline is None or baseline <= 0:
        return None
    return round(100 * (1 - value / baseline), 1)


def call_openai_reader(
    api_base: str,
    api_key: str,
    model_name: str,
    content: list[dict],
    max_tokens: int = 64,
    timeout: int = 180,
    max_attempts: int = 4,
) -> dict:
    """Call an OpenAI-compatible frozen multimodal reader (e.g., vLLM serving qwen3.8-27b-fp8)."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_attempts):
        t0 = monotonic()
        try:
            req = urllib.request.Request(
                url,
                data=raw_body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lat = monotonic() - t0
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            img_toks = (usage.get("prompt_tokens_details") or {}).get("image_tokens")
            return {
                "raw_output": text.strip(),
                "raw_text": text,
                "finish_reason": data["choices"][0].get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "image_tokens": img_toks if type(img_toks) is int and img_toks >= 0 else None,
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "latency_s": round(lat, 3),
            }
        except Exception as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(f"Reader API failed after {max_attempts} attempts: {exc}") from exc
            sleep(2.0 * (attempt + 1))


def paired_cluster_bootstrap_ci(
    clusters_by_id: dict[str, str],
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    n_boot: int = 10000,
    seed: int = 20261204,
) -> list[float]:
    by_cl = defaultdict(list)
    for item_id, cl_key in clusters_by_id.items():
        by_cl[cl_key].append(float(vals_a[item_id]) - float(vals_b[item_id]))
    clusters = list(by_cl.values())
    n_cl = len(clusters)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        s = 0.0
        n = 0
        for _ in range(n_cl):
            cl = clusters[rng.randrange(n_cl)]
            s += sum(cl)
            n += len(cl)
        deltas.append(s / max(1, n))
    deltas.sort()
    return [round(deltas[int(0.025 * n_boot)], 4), round(deltas[int(0.975 * n_boot)], 4)]
