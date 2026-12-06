"""SieveVL-0.8B architecture and exact dual-granularity input serialization.

Matches the Information Fusion paper implementation character-for-character across:
  - document_page   : multi-page document routing (MP-DocVQA, 1280/1536 px)
  - image           : single-image fine-grained reranking (Visual-RAG)
  - image_pair      : two-image query + candidate verification (MRAG-Bench)
  - document_region : intra-page layout unit pointer grounding (FUNSD, XFUND)
  - table / text    : structured table-cell pointer & text passage verification
"""

from math import sqrt
from pathlib import Path
import re

from PIL import Image
import torch
from torch import nn

Image.MAX_IMAGE_PIXELS = None

MARKER = "<|object_ref_end|>"
CONTROL = re.compile(r"<\|[^\n]{1,100}?\|>")
QUESTION_PROMPT = (
    'Decide whether the current candidate provides useful evidence for the question. '
    'Answer only "Yes" or "No".'
)
TARGETS = (
    r"language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|gate_proj|up_proj|down_proj)"
)


def clean(value) -> str:
    return CONTROL.sub(lambda match: match[0].replace("<", "[").replace(">", "]"), str(value))


def resize_max_side(img: Image.Image, max_side: int | None) -> Image.Image:
    rgb = img.convert("RGB")
    if max_side is not None and max(rgb.size) > max_side:
        out = rgb.copy()
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return out
    return rgb


def open_resized(path: str | Path, max_side: int | None = None) -> Image.Image:
    with Image.open(path) as img:
        return resize_max_side(img, max_side)


def serialize_candidate(question: str, modality: str, candidate: dict, unit_order=None):
    """Build exact prompt prefix/footer and visible units for SieveVL-0.8B."""
    units = candidate.get("units", []) if unit_order is None else unit_order
    if modality == "document_page":
        p_idx = int(candidate["page_idx"]) + 1
        n_pages = int(candidate["num_pages"])
        prefix = f"{QUESTION_PROMPT}\nQuestion: {clean(question)}\nDocument page {p_idx} of {n_pages}:\n"
        return prefix, "", []

    prefix = f"{QUESTION_PROMPT}\nQuestion: {clean(question)}\nCurrent candidate:\n"
    if modality == "text":
        parts = candidate["parts"]
        title = f"Title: {clean(parts['title'])}\n" if parts.get("title") else ""
        return prefix + title + clean(parts["text"]), "", []
    if modality == "table":
        title = f"Table: {clean(candidate['title'])}\n" if candidate.get("title") else ""
        lines = [f"{clean(u['header'])}: {clean(u['text'])}{MARKER}" for u in units]
        return prefix + title + "\n".join(lines), "", units
    if modality in {"document_region", "image"}:
        footer = ""
        if modality == "document_region":
            w, h = candidate["media"]["width"], candidate["media"]["height"]
            lines = []
            for u in units:
                x1, y1, x2, y2 = u["box_xyxy"]
                a, b, d, e = [round(v * 1000 / size) for v, size in zip((x1, y1, x2, y2), (w, h, w, h))]
                lines.append(f"<|box_start|>({a},{b}),({d},{e})<|box_end|>{MARKER}")
            footer = "\nCandidate regions (coordinates within the displayed crop):\n" + "\n".join(lines)
        return prefix, footer, units if modality == "document_region" else []
    raise ValueError(f"Unexpected modality: {modality}")


def format_mrag_question(question: str, options: dict | None = None) -> str:
    """Format an MRAG-Bench multiple-choice question identically to evaluation."""
    if options:
        opts = "\n".join(f"{k}. {clean(options[k])}" for k in ("A", "B", "C", "D") if k in options)
        return f"Question: {clean(question)}\nChoices:\n{opts}"
    q_raw = question.strip()
    return q_raw if q_raw.startswith("Question:") else f"Question: {clean(q_raw)}"


def build_image_pair_content(question: str, options: dict | None = None) -> list[dict]:
    """Exact two-image Query + Candidate message payload (MRAG-Bench schema)."""
    q_block = format_mrag_question(question, options)
    return [
        {"type": "text", "text": f"{QUESTION_PROMPT}\n{q_block}\nQuery image:\n"},
        {"type": "image"},
        {"type": "text", "text": "\nCurrent candidate:\n"},
        {"type": "image"},
    ]


class SieveVLScorer(nn.Module):
    """Unified 0.873B single-pass non-AR scorer with dual support and bilinear pointer heads."""

    def __init__(self, backbone: nn.Module | None = None, hidden_size: int = 1024, pointer_dim: int = 128):
        super().__init__()
        self.backbone = backbone
        self.score = nn.Linear(hidden_size, 1)
        self.query = nn.Linear(hidden_size, pointer_dim, bias=False)
        self.key = nn.Linear(hidden_size, pointer_dim, bias=False)
        self.unit_bias = nn.Linear(hidden_size, 1)

    def forward(self, model_input: dict, last: torch.Tensor, positions: torch.Tensor | None, use_citations: bool):
        h = self.backbone(**model_input, use_cache=False, return_dict=True).last_hidden_state
        index = torch.arange(h.shape[0], device=h.device)
        final = h[index, last].float()
        support = self.score(final).squeeze(-1).float()
        if not use_citations or positions is None:
            return support, None
        units = h[index[:, None], positions].float()
        scores = (self.key(units) * self.query(final)[:, None, :]).sum(-1) / sqrt(self.query.out_features)
        return support, (scores + self.unit_bias(units).squeeze(-1)).float()
