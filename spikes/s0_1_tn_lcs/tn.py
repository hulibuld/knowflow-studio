"""Archived Spike S0-1 TN compatibility shim.

``backend.core.tn`` is the single source of truth for text normalization,
polyphone lexicon resolution, and deterministic Beat text compilation.
This module re-exports its public and test-covered symbols so legacy Spike
S0-1 scripts and tests stay runnable without maintaining a duplicate copy.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backend.core.tn import (  # noqa: E402, F401
    CompiledBeatScript,
    PronOverride,
    TNChange,
    TextSpan,
    _expand_plain_segment_to_pieces,
    _expand_single_tn_match,
    _format_ad_year,
    _format_signed_percent,
    _int_section_to_zh,
    _is_excluded_by_context,
    _normalize_syllable,
    _parse_simple_lexicon_yaml,
    _split_plain_by_lexicon,
    compile_beat_text,
    digits_to_zh,
    format_tn_summary,
    int_to_zh,
    load_polyphone_lexicon,
    normalize_fullwidth_alnum,
    number_to_zh,
)

__all__ = [
    "CompiledBeatScript",
    "PronOverride",
    "TNChange",
    "TextSpan",
    "compile_beat_text",
    "digits_to_zh",
    "format_tn_summary",
    "int_to_zh",
    "load_polyphone_lexicon",
    "normalize_fullwidth_alnum",
    "number_to_zh",
]
