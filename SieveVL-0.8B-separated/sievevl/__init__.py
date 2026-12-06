"""SieveVL-0.8B: Sub-billion dual-granularity multimodal evidence fusion and localization."""

from .loader import load
from .model import MARKER, QUESTION_PROMPT, TARGETS, SieveVLScorer, clean, open_resized, serialize_candidate
from .score import score_candidate, score_image_pair, score_pages, score_region

__all__ = [
    "MARKER",
    "QUESTION_PROMPT",
    "TARGETS",
    "SieveVLScorer",
    "clean",
    "open_resized",
    "serialize_candidate",
    "load",
    "score_candidate",
    "score_pages",
    "score_image_pair",
    "score_region",
]
