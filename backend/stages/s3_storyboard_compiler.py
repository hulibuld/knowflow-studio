"""Stage 3 Storyboard Generator & Deterministic Compiler (`03_storyboard.yaml` -> `03_storyboard_compiled.json`).

Implements M1-2 acceptance criteria (Blueprint v3.4 & Task Book v2.4):
1. Optional `--style-profile <dir>` slot (`CLI > --style-profile > default`, `effective_visual_change_s >= 3.5s`)
   and default visual spec (`templates/DESIGN.default.md`).
2. Composite key `(ch01, b01)` binding against `02_script_compiled.json` with fail-fast missing/orphan
   Beat detection and strict Pydantic v2 5+1 primitive hard budgets (`StoryboardCompiledArtifact`).
3. Precision anti-hallucination gate for `data_chart`:
   - Multi-sentence / Markdown-table `source_quotes[]` normalized substring verification against source corpus
   - Numeric point grounding with optional `unit_scale` and `<= 1%` relative / 1-decimal rounding tolerance
   - Explicit `is_illustrative: true` fallback + `WARN` when `total_data_charts >= 2` and ratio `> 25%`
4. Precision 3-gram Containment dedup (`<= 60%`) on non-quote, non-proper-noun body text of
   `editorial_card` and `split_compare` (explicitly exempting `evidence_doc.quote_body` and chart labels).
5. Transactional `ruamel.yaml` comment-preserving single-Beat Auto-Repair (`max_retries=2`),
   atomic write-back only on full pass + recomputed `source_sha256`.
6. Per-chapter `visual_hash` (decoupled from `audio_hash` & YAML comments) and `asset_manifest.json`
   license gate (`unknown` blocks in `--prod`, warns in `--preview`).
"""

from __future__ import annotations

import argparse
import io
import json
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.core.storage import (
    atomic_write_json,
    atomic_write_text,
    canonical_json_hash,
    sha256_bytes,
    sha256_file,
)
from backend.core.telemetry import CostGuard
from backend.providers.llm.openai_compat import OpenAICompatClient
from backend.schemas.common import AssetLicenseType, AssetManifest, AssetManifestEntry
from backend.schemas.storyboard import (
    PrimitiveType,
    StoryboardCompiledArtifact,
)
from backend.stages.s2_script_compiler import (
    MIN_VISUAL_CHANGE_S,
    ResolvedStyleConfig,
    resolve_script_style_config,
)

MAX_AUTO_REPAIR_RETRIES = 2
CONTAINMENT_THRESHOLD = 0.60
ILLUSTRATIVE_WARN_RATIO = 0.25
ILLUSTRATIVE_WARN_MIN_CHARTS = 2
NUMERIC_REL_TOL = 0.01  # <= 1%

_DEFAULT_DESIGN_MD = (
    "# KnowFlow Default Design System\n"
    "Editorial 1920x1080 light theme (`editorial_light`), high contrast, tabular numerals, "
    "3.5s minimum visual change floor, SmartSub bottom safe zone, top-right AI disclosure badge.\n"
)

_QUOTED_SPAN_RE = re.compile(
    r"「[^」]*」|『[^』]*』|“[^”]*”|《[^》]*》|\"[^\"]*\"|'[^']*'"
)
_NON_ALNUM_CJK_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_SOURCE_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(%|万亿|千亿|百亿|十亿|千万|百万|十万|亿|万|千|百)?"
)
_CHINESE_UNIT_MULT: Dict[str, float] = {
    "百": 1e2,
    "千": 1e3,
    "万": 1e4,
    "十万": 1e5,
    "百万": 1e6,
    "千万": 1e7,
    "亿": 1e8,
    "十亿": 1e9,
    "百亿": 1e10,
    "千亿": 1e11,
    "万亿": 1e12,
}
_MIN_SOURCE_QUOTE_LEN = 4
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv"}


class StoryboardCompileError(ValueError):
    """Structured Stage 3 storyboard compilation or gate violation error."""

    def __init__(
        self,
        message: str,
        *,
        chapter_id: Optional[str] = None,
        beat_id: Optional[str] = None,
        field: Optional[str] = None,
        repairable: bool = True,
    ) -> None:
        super().__init__(message)
        self.chapter_id = chapter_id
        self.beat_id = beat_id
        self.field = field
        self.repairable = repairable


@dataclass
class StoryboardCompileResult:
    artifact: Dict[str, Any]
    style_config: ResolvedStyleConfig
    repaired_beats: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    asset_manifest: Optional[Dict[str, Any]] = None
    output_path: Optional[Path] = None
    asset_manifest_path: Optional[Path] = None


def _load_ruamel_yaml() -> Any:
    """Return a configured round-trip `ruamel.yaml.YAML` instance."""
    from ruamel.yaml import YAML

    yml = YAML(typ="rt")
    yml.preserve_quotes = True
    yml.indent(mapping=2, sequence=4, offset=2)
    yml.width = 4096
    return yml


def _parse_storyboard_yaml_rt(yaml_text: str) -> Tuple[Any, Any]:
    """Parse `03_storyboard.yaml` preserving comments via `ruamel.yaml`. Returns `(yml, doc)`."""
    yml = _load_ruamel_yaml()
    clean = yaml_text.lstrip("\ufeff")
    try:
        doc = yml.load(clean)
    except Exception as exc:
        raise StoryboardCompileError(f"Malformed YAML in 03_storyboard.yaml: {exc}", field="yaml") from exc
    if not isinstance(doc, dict):
        raise StoryboardCompileError(
            f"03_storyboard.yaml root must be a YAML mapping, got {type(doc).__name__}.",
            field="yaml",
        )
    return yml, doc


def _dump_storyboard_yaml_rt(
    yml: Any,
    doc: Any,
    *,
    leading_boms: int = 0,
    newline: str = "\n",
) -> str:
    buf = io.StringIO()
    yml.dump(doc, buf)
    out = buf.getvalue()
    if newline == "\r\n":
        out = out.replace("\r\n", "\n").replace("\n", "\r\n")
    if leading_boms > 0:
        return ("\ufeff" * leading_boms) + out
    return out


def _to_plain_data(obj: Any) -> Any:
    """Convert `ruamel.yaml` CommentedMap / CommentedSeq / Scalar types into plain Python objects."""
    if isinstance(obj, dict):
        return {str(k): _to_plain_data(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_data(v) for v in obj]
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, str):
        return str(obj)
    return obj


def load_design_spec(
    *,
    design_md_path: Optional[Path | str] = None,
    style_profile_dir: Optional[Path | str] = None,
) -> Tuple[str, str]:
    """Load visual design markdown (`CLI > --style-profile/DESIGN.md > backend/assets/DESIGN.default.md`)."""
    candidates: List[Path] = []
    if design_md_path is not None:
        p = Path(design_md_path).expanduser()
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Design markdown file not found: {p}")
        text = p.read_text(encoding="utf-8")
        return text, sha256_bytes(text.encode("utf-8"))

    if style_profile_dir is not None:
        candidates.append(Path(style_profile_dir).expanduser() / "DESIGN.md")

    packaged_default = Path(__file__).resolve().parents[1] / "assets" / "DESIGN.default.md"
    candidates.append(packaged_default)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            text = cand.read_text(encoding="utf-8")
            return text, sha256_bytes(text.encode("utf-8"))

    return _DEFAULT_DESIGN_MD, sha256_bytes(_DEFAULT_DESIGN_MD.encode("utf-8"))


def normalize_for_quote_match(text: str) -> str:
    """Normalize text for multi-sentence and Markdown-table `source_quotes[]` substring matching."""
    norm = unicodedata.normalize("NFKC", text)
    # Strip Markdown table separator lines and collapse pipe delimiters into spaces
    lines: List[str] = []
    for ln in norm.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"[\|\s:\-]+", s):
            continue
        s = s.replace("|", " ")
        lines.append(s)
    joined = " ".join(lines)
    # Normalize whitespace and unify common punctuation spacing
    joined = re.sub(r"\s+", " ", joined).strip().lower()
    # Remove spaces adjacent to CJK characters for resilient Chinese quote matching
    joined = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", joined)
    return joined


def _extract_source_numbers(quotes: Sequence[str]) -> List[Tuple[float, bool]]:
    """Extract numeric values from `source_quotes[]` as `(value, is_percent)` tuples."""
    out: List[Tuple[float, bool]] = []
    for q in quotes:
        norm = unicodedata.normalize("NFKC", q)
        for m in _SOURCE_NUM_RE.finditer(norm):
            raw_num = m.group(1).replace(",", "")
            if raw_num.startswith("-") and m.start() > 0:
                prefix = norm[: m.start()].rstrip()
                if prefix and (prefix[-1].isdigit() or prefix[-1] in "%万亿千百元年日月"):
                    raw_num = raw_num[1:]
            unit = m.group(2) or ""
            try:
                base_val = float(raw_num)
            except ValueError:
                continue
            if not math.isfinite(base_val):
                continue
            if unit == "%":
                out.append((base_val, True))
                out.append((base_val / 100.0, True))
            elif unit in _CHINESE_UNIT_MULT:
                mult = _CHINESE_UNIT_MULT[unit]
                out.append((base_val * mult, False))
                # Also keep unscaled base value if chart declares unit_label="万元" without unit_scale
                out.append((base_val, False))
            else:
                out.append((base_val, False))
    return out


def _number_matches_source(
    point_value: float,
    source_numbers: Sequence[Tuple[float, bool]],
    *,
    unit_scale: Optional[float] = None,
) -> bool:
    """Check whether `point_value` matches any extracted source number within `unit_scale` & `<= 1%` / 1-dp tol."""
    if isinstance(point_value, bool) or not math.isfinite(float(point_value)):
        return False
    val_f = float(point_value)
    scaled_val: Optional[float] = None
    if unit_scale is not None:
        if isinstance(unit_scale, bool) or not math.isfinite(float(unit_scale)) or float(unit_scale) <= 0.0:
            raise ValueError(f"unit_scale must be finite and > 0, got {unit_scale!r}")
        cand_scaled = val_f * float(unit_scale)
        if math.isfinite(cand_scaled):
            scaled_val = cand_scaled

    for src_val, is_pct in source_numbers:
        # For percentage source numbers, only compare unscaled (12.5 or 0.125) to avoid unit_scale amplification
        cands = [val_f] if is_pct else ([val_f, scaled_val] if scaled_val is not None else [val_f])
        for cand in cands:
            if abs(cand - src_val) <= 1e-9:
                return True
            denom = abs(src_val)
            if denom > 0.0 and (abs(cand - src_val) / denom) <= NUMERIC_REL_TOL + 1e-12:
                return True
            # 1-decimal-place rounding tolerance: support both banker's round() and ROUND_HALF_UP (e.g., 1.25 -> 1.3)
            if denom >= 0.5:
                if abs(cand - round(src_val, 1)) <= 1e-9:
                    return True
                try:
                    half_up_1dp = float(Decimal(str(src_val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
                except (InvalidOperation, ValueError):
                    half_up_1dp = None
                if half_up_1dp is not None and abs(cand - half_up_1dp) <= 1e-9:
                    return True
    return False


def validate_data_chart_grounding(
    payload: Dict[str, Any],
    *,
    normalized_corpus: str,
    chapter_id: str,
    beat_id: str,
) -> None:
    """Enforce Stage 3 anti-hallucination rules on a `data_chart` payload."""
    if payload.get("is_illustrative"):
        return

    quotes = payload.get("source_quotes") or []
    if not quotes:
        raise StoryboardCompileError(
            f"DATA_CHART_UNGROUNDED ({chapter_id}, {beat_id}): "
            "data_chart requires non-empty source_quotes unless is_illustrative=true.",
            chapter_id=chapter_id,
            beat_id=beat_id,
            field="source_quotes",
        )

    for idx, q in enumerate(quotes):
        nq = normalize_for_quote_match(str(q))
        has_text_context = bool(re.search(r"[\u4e00-\u9fffA-Za-z]", nq))
        is_multi_col_md_table_row = ("|" in str(q)) and len(nq.split()) >= 3 and len(nq) >= 10
        if len(nq) < _MIN_SOURCE_QUOTE_LEN or (not has_text_context and not is_multi_col_md_table_row):
            raise StoryboardCompileError(
                f"DATA_CHART_QUOTE_TOO_TRIVIAL ({chapter_id}, {beat_id}): "
                f"source_quotes[{idx}]={q!r} is too short or bare numeric without source context.",
                chapter_id=chapter_id,
                beat_id=beat_id,
                field="source_quotes",
            )
        if nq not in normalized_corpus:
            raise StoryboardCompileError(
                f"DATA_CHART_QUOTE_NOT_FOUND ({chapter_id}, {beat_id}): "
                f"source_quotes[{idx}] not found in source text: {q!r}. "
                "Quote verbatim from source or set is_illustrative: true.",
                chapter_id=chapter_id,
                beat_id=beat_id,
                field="source_quotes",
            )

    source_nums = _extract_source_numbers([str(q) for q in quotes])
    unit_scale = payload.get("unit_scale")
    unit_scale_f = float(unit_scale) if unit_scale is not None else None

    for idx, pt in enumerate(payload.get("points") or []):
        val = float(pt["value"])
        if not _number_matches_source(val, source_nums, unit_scale=unit_scale_f):
            raise StoryboardCompileError(
                f"DATA_CHART_VALUE_UNGROUNDED ({chapter_id}, {beat_id}): "
                f"points[{idx}] ({pt.get('label')!r}={val}) has no match in source_quotes "
                f"within unit_scale={unit_scale_f} and <=1% / 1-dp tolerance. "
                "Ground in source_quotes or set is_illustrative: true.",
                chapter_id=chapter_id,
                beat_id=beat_id,
                field="points",
            )


def _char_3grams(text: str) -> Set[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    cleaned = _NON_ALNUM_CJK_RE.sub("", norm)
    if len(cleaned) < 3:
        return set()
    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def compute_3gram_containment(
    card_body_texts: Sequence[str],
    beat_spoken: str,
    *,
    proper_nouns: Sequence[str] = (),
) -> float:
    """Compute `|3-gram(card_body) ∩ 3-gram(beat_spoken)| / |3-gram(card_body)|` excluding quotes & proper nouns."""
    spoken_grams = _char_3grams(beat_spoken)
    if not spoken_grams:
        return 0.0

    # Normalize proper nouns (NFKC + lowercase) before stripping
    sorted_nouns = sorted(
        {
            unicodedata.normalize("NFKC", n).strip().lower()
            for n in proper_nouns
            if n and n.strip()
        },
        key=len,
        reverse=True,
    )
    sentinel = "\x00"
    card_grams: Set[str] = set()
    for seg in card_body_texts:
        norm_seg = unicodedata.normalize("NFKC", str(seg)).lower()
        total_alnum = len(_NON_ALNUM_CJK_RE.sub("", norm_seg))
        # Only strip quoted spans if they do not consume >50% of the bullet (prevents full-bullet quote evasion)
        without_quotes = _QUOTED_SPAN_RE.sub(sentinel, norm_seg)
        remaining_alnum = len(_NON_ALNUM_CJK_RE.sub("", without_quotes))
        cleaned = without_quotes if (total_alnum > 0 and remaining_alnum >= max(3, total_alnum // 2)) else norm_seg
        for noun in sorted_nouns:
            cleaned = cleaned.replace(noun, sentinel)
        # Split ONLY on sentinel boundaries so ordinary space padding cannot evade 3-gram extraction
        for chunk in cleaned.split(sentinel):
            card_grams.update(_char_3grams(chunk))

    if not card_grams:
        return 0.0
    overlap = card_grams.intersection(spoken_grams)
    return len(overlap) / len(card_grams)


def validate_beat_containment(
    payload: Dict[str, Any],
    *,
    beat_spoken: str,
    proper_nouns: Sequence[str],
    chapter_id: str,
    beat_id: str,
) -> float:
    """Enforce 3-gram Containment <= 60% strictly on `editorial_card` and `split_compare`."""
    prim = str(payload.get("primitive", ""))
    if prim == PrimitiveType.EDITORIAL_CARD.value:
        body_items = list(payload.get("bullets") or [])
    elif prim == PrimitiveType.SPLIT_COMPARE.value:
        body_items = list(payload.get("left_items") or []) + list(payload.get("right_items") or [])
    else:
        # Explicitly exempt evidence_doc.quote_body, data_chart structural labels, timeline_cycle, media_stage
        return 0.0

    ratio = compute_3gram_containment(body_items, beat_spoken, proper_nouns=proper_nouns)
    if ratio > CONTAINMENT_THRESHOLD + 1e-12:
        raise StoryboardCompileError(
            f"CONTAINMENT_TOO_HIGH ({chapter_id}, {beat_id}): "
            f"{prim} 3-gram containment={ratio:.1%} > {CONTAINMENT_THRESHOLD:.0%} against beat.spoken. "
            "Distill bullets into concise non-redundant visual takeaways.",
            chapter_id=chapter_id,
            beat_id=beat_id,
            field="containment",
        )
    return ratio


def validate_layout_diversity(
    compiled_chapters: Sequence[Dict[str, Any]],
    *,
    strict: bool = False,
) -> List[str]:
    """FredTalk-inspired whole-episode layout diversity gate (`>= 4` beats: <=50% single primitive, no 3x consecutive same primitive+variant)."""
    flat_beats: List[Tuple[str, str, str, Optional[str]]] = []
    for ch in compiled_chapters:
        ch_id = str(ch["chapter_id"])
        for b in ch.get("beats") or []:
            prim = str((b.get("payload") or {}).get("primitive", ""))
            var = b.get("variant")
            flat_beats.append((ch_id, str(b["beat_id"]), prim, str(var) if var is not None else None))

    total = len(flat_beats)
    if total < 4:
        return []

    warnings: List[str] = []
    counts: Dict[str, int] = {}
    for _, _, prim, _ in flat_beats:
        counts[prim] = counts.get(prim, 0) + 1
    for prim, cnt in sorted(counts.items()):
        share = cnt / total
        if share > 0.50 + 1e-9:
            msg = (
                f"WARN: LAYOUT_MONOTONY_DOMINANCE: primitive={prim!r} accounts for {cnt}/{total} "
                f"({share * 100:.1f}% > 50%) of episode beats; diversify visual primitives."
            )
            if strict:
                raise StoryboardCompileError(msg, field="layout_diversity", repairable=False)
            warnings.append(msg)

    run_len = 1
    for idx in range(1, total):
        prev_sig = (flat_beats[idx - 1][2], flat_beats[idx - 1][3])
        cur_sig = (flat_beats[idx][2], flat_beats[idx][3])
        if cur_sig == prev_sig:
            run_len += 1
            if run_len == 3:
                ch_id, b_id, prim, var = flat_beats[idx]
                msg = (
                    f"WARN: LAYOUT_MONOTONY_CONSECUTIVE ({ch_id}, {b_id}): "
                    f">=3 consecutive beats share primitive={prim!r}, variant={var!r}."
                )
                if strict:
                    raise StoryboardCompileError(
                        msg, chapter_id=ch_id, beat_id=b_id, field="layout_diversity", repairable=False
                    )
                warnings.append(msg)
        else:
            run_len = 1
    return warnings


def _validate_single_beat_payload(
    raw_beat: Dict[str, Any],
    *,
    chapter_id: str,
    beat_id: str,
    beat_spoken: str,
    proper_nouns: Sequence[str],
    normalized_corpus: str,
) -> Dict[str, Any]:
    """Run all Stage 3 gates on one Beat: Pydantic schema + anti-hallucination + 3-gram Containment."""
    from backend.schemas.storyboard import BeatStoryboardSchema

    candidate = dict(raw_beat)
    candidate["chapter_id"] = chapter_id
    candidate["beat_id"] = beat_id
    candidate.setdefault("primitive_min_dur_ms", 3000)
    candidate.setdefault("sfx_cue", None)
    try:
        validated = BeatStoryboardSchema.model_validate(candidate)
    except Exception as exc:
        is_payload_only = False
        if hasattr(exc, "errors") and callable(exc.errors):
            errs = exc.errors()
            if errs and all(len(e.get("loc", ())) > 0 and e["loc"][0] == "payload" for e in errs):
                is_payload_only = True
        raise StoryboardCompileError(
            f"SCHEMA_VALIDATION_FAILED ({chapter_id}, {beat_id}): {exc}",
            chapter_id=chapter_id,
            beat_id=beat_id,
            field="payload" if is_payload_only else "beat",
            repairable=is_payload_only,
        ) from exc

    beat_dict = validated.model_dump(mode="json")
    payload_dict = beat_dict["payload"]

    if payload_dict["primitive"] == PrimitiveType.DATA_CHART.value:
        validate_data_chart_grounding(
            payload_dict,
            normalized_corpus=normalized_corpus,
            chapter_id=chapter_id,
            beat_id=beat_id,
        )

    validate_beat_containment(
        payload_dict,
        beat_spoken=beat_spoken,
        proper_nouns=proper_nouns,
        chapter_id=chapter_id,
        beat_id=beat_id,
    )
    return beat_dict


def _request_llm_storyboard_repair(
    llm_client: OpenAICompatClient,
    *,
    chapter_id: str,
    beat_id: str,
    current_payload: Dict[str, Any],
    beat_display: str,
    beat_spoken: str,
    reason: str,
) -> Dict[str, Any]:
    """Ask LLM to repair ONLY one Beat's `payload` JSON object."""
    system_prompt = (
        "你是泛科普视频分镜局部修复器。只输出修复后的单个 Beat `payload` 合法 JSON 对象，"
        "不要输出 Markdown 代码块、解释或外层包装。严格遵守原语字数上限、"
        "`editorial_card`/`split_compare` 与旁白 3-gram 重合率 <= 60%、"
        "`data_chart` 必须逐句引用原文或标 `is_illustrative: true`。"
    )
    user_prompt = (
        f"需要修复 ({chapter_id}, {beat_id}) 的 payload。\n"
        f"失败原因：{reason}\n"
        f"对应旁白（display）：{beat_display}\n"
        f"对应口播（spoken）：{beat_spoken}\n"
        f"当前 payload：\n{json.dumps(current_payload, ensure_ascii=False, indent=2)}\n\n"
        "请只返回修复后的 payload JSON 对象。"
    )
    resp = llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        operation=f"s3_auto_repair_{chapter_id}_{beat_id}",
        category="llm_auto_repair",
        temperature=0.2,
        max_tokens=1024,
    )
    raw = resp.content.strip()
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Auto-repair LLM did not return valid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Auto-repair LLM payload must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _flatten_comment_tokens(val: Any) -> List[Any]:
    """Flatten a CommentToken or nested list of CommentTokens into a flat list."""
    out: List[Any] = []
    if val is None:
        return out
    if isinstance(val, list):
        for item in val:
            out.extend(_flatten_comment_tokens(item))
    elif hasattr(val, "value"):
        out.append(val)
    return out


def _collect_trailing_comments(node: Any) -> List[Any]:
    """Recursively collect trailing/post CommentTokens attached to a ruamel.yaml node."""
    tokens: List[Any] = []
    ca = getattr(node, "ca", None)
    if ca is not None:
        items = getattr(ca, "items", None)
        if isinstance(items, dict):
            # CommentedSeq stores item EOL/trailing comments in slot 0; CommentedMap stores them in slot 2
            slots = (0, 2) if isinstance(node, list) else (2,)
            for entry in items.values():
                if isinstance(entry, list):
                    for slot in slots:
                        if len(entry) > slot and entry[slot] is not None:
                            tokens.extend(_flatten_comment_tokens(entry[slot]))
        end_tok = getattr(ca, "end", None)
        if end_tok is not None:
            tokens.extend(_flatten_comment_tokens(end_tok))
    if isinstance(node, dict):
        for v in node.values():
            tokens.extend(_collect_trailing_comments(v))
    elif isinstance(node, list):
        for v in node:
            tokens.extend(_collect_trailing_comments(v))
    return tokens


def _merge_comment_tokens(tokens: List[Any]) -> Any:
    """Merge one or more ruamel.yaml CommentTokens into a single emitter-safe CommentToken."""
    flat = _flatten_comment_tokens(tokens)
    if not flat:
        return None
    if len(flat) == 1:
        return flat[0]
    from ruamel.yaml.tokens import CommentToken

    parts: List[str] = []
    for tok in flat:
        val = str(getattr(tok, "value", ""))
        if not val:
            continue
        if not val.endswith("\n"):
            val += "\n"
        parts.append(val)
    merged_text = "".join(parts)
    ref = flat[0]
    return CommentToken(merged_text, getattr(ref, "start_mark", None), None)


def _attach_trailing_comment_to_last_key(mapping_node: Any, tokens: List[Any]) -> None:
    """Re-attach rescued trailing comment tokens safely without breaking empty flow containers (`[]`/`{}`)."""
    flat = _flatten_comment_tokens(tokens)
    if not flat or not isinstance(mapping_node, dict) or not mapping_node:
        return
    ca = getattr(mapping_node, "ca", None)
    if ca is None or not hasattr(ca, "items"):
        return
    # Prefer the last key whose value is NOT an empty list/dict (`[]`/`{}`), because attaching
    # ca.items[k][2] to an empty flow container makes ruamel.yaml emit comments between `k:` and `[]` (invalid YAML).
    safe_keys = [
        k for k in mapping_node.keys()
        if not (isinstance(mapping_node[k], (list, dict)) and len(mapping_node[k]) == 0)
    ]
    if not safe_keys:
        end_existing = _flatten_comment_tokens(getattr(ca, "end", None))
        merged = _merge_comment_tokens([*end_existing, *flat])
        if merged is not None:
            ca.end = [merged]
        return
    last_key = safe_keys[-1]
    existing = ca.items.get(last_key)
    if not isinstance(existing, list):
        existing = [None, None, None, None]
        ca.items[last_key] = existing
    while len(existing) < 4:
        existing.append(None)
    # ruamel.yaml emitter requires slot 2 (post-comment) to be a single CommentToken, never a list
    combined: List[Any] = []
    if existing[2] is not None:
        combined.extend(_flatten_comment_tokens(existing[2]))
    combined.extend(flat)
    existing[2] = _merge_comment_tokens(combined)


def _patch_rt_seq_in_place(seq_node: Any, new_items: List[Any]) -> List[Any]:
    """Mutate a `ruamel.yaml` CommentedSeq in place to preserve surviving item comments; return rescued trailing comments."""
    rescued: List[Any] = []
    ca = getattr(seq_node, "ca", None)
    old_len = len(seq_node)
    new_len = len(new_items)
    # Collect trailing comments from items that will be truncated
    if new_len < old_len:
        for idx in range(new_len, old_len):
            rescued.extend(_collect_trailing_comments(seq_node[idx]))
            if ca is not None and isinstance(getattr(ca, "items", None), dict):
                entry = ca.items.pop(idx, None)
                if isinstance(entry, list):
                    for slot in (0, 2):
                        if len(entry) > slot and entry[slot] is not None:
                            rescued.extend(_flatten_comment_tokens(entry[slot]))
    for idx in range(min(old_len, new_len)):
        if isinstance(seq_node[idx], dict) and isinstance(new_items[idx], dict):
            _patch_rt_mapping_in_place(seq_node[idx], new_items[idx])
        elif isinstance(seq_node[idx], list) and isinstance(new_items[idx], list):
            rescued.extend(_patch_rt_seq_in_place(seq_node[idx], new_items[idx]))
        else:
            if isinstance(seq_node[idx], (dict, list)):
                rescued.extend(_collect_trailing_comments(seq_node[idx]))
            seq_node[idx] = new_items[idx]
    if new_len < old_len:
        del seq_node[new_len:]
    elif new_len > old_len:
        seq_node.extend(new_items[old_len:])
    return rescued


def _patch_rt_mapping_in_place(target_node: Any, new_data: Dict[str, Any]) -> None:
    """Update a `ruamel.yaml` CommentedMap in-place to preserve surrounding, list, and sibling comments."""
    if not isinstance(target_node, dict):
        raise ValueError("Target YAML payload node is not a mapping.")
    rescued_tokens: List[Any] = []
    ca = getattr(target_node, "ca", None)

    # Rescue comments from keys being deleted (e.g. during primitive switch)
    for old_k in [k for k in list(target_node.keys()) if k not in new_data]:
        rescued_tokens.extend(_collect_trailing_comments(target_node[old_k]))
        if ca is not None and isinstance(getattr(ca, "items", None), dict):
            entry = ca.items.pop(old_k, None)
            if isinstance(entry, list) and len(entry) >= 3 and entry[2] is not None:
                rescued_tokens.extend(_flatten_comment_tokens(entry[2]))
        del target_node[old_k]

    # Update existing keys in place or append new keys
    for k, v in new_data.items():
        if k in target_node and isinstance(target_node[k], dict) and isinstance(v, dict):
            _patch_rt_mapping_in_place(target_node[k], v)
        elif k in target_node and isinstance(target_node[k], list) and isinstance(v, list):
            rescued_tokens.extend(_patch_rt_seq_in_place(target_node[k], v))
        else:
            if k in target_node and isinstance(target_node[k], (dict, list)):
                rescued_tokens.extend(_collect_trailing_comments(target_node[k]))
            target_node[k] = v

    if rescued_tokens:
        _attach_trailing_comment_to_last_key(target_node, rescued_tokens)


def _compute_chapter_visual_hash(
    *,
    chapter_id: str,
    theme_id: str,
    effective_visual_change_s: float,
    design_sha256: str,
    beats: List[Dict[str, Any]],
) -> str:
    """Compute chapter `visual_hash` strictly from visual layout & design inputs (decoupled from audio/comments)."""
    visual_beats = [
        {k: v for k, v in b.items() if k not in ("approved", "protected")}
        for b in beats
    ]
    payload = {
        "chapter_id": chapter_id,
        "theme_id": theme_id,
        "effective_visual_change_s": round(float(effective_visual_change_s), 4),
        "design_sha256": design_sha256,
        "beats": visual_beats,
    }
    return canonical_json_hash(payload)


def _infer_asset_kind(path_str: str) -> str:
    ext = Path(path_str).suffix.lower()
    if ext in _VIDEO_EXTS:
        return "video"
    return "image"


def _resolve_and_validate_asset_manifest(
    *,
    job_id: str,
    referenced_asset_ids: Sequence[str],
    asset_manifest_data: Optional[Dict[str, Any]],
    assets_dir: Optional[Path | str],
    prod: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate referenced `media_stage` assets against `asset_manifest.json` and license gate."""
    if not referenced_asset_ids and asset_manifest_data is None:
        return None, []

    if asset_manifest_data is not None:
        try:
            manifest = AssetManifest.model_validate(asset_manifest_data)
        except Exception as exc:
            raise StoryboardCompileError(
                f"Invalid asset_manifest.json: {exc}",
                field="asset_manifest",
            ) from exc
    else:
        manifest = AssetManifest(job_id=job_id, assets=[])

    by_id: Dict[str, AssetManifestEntry] = {a.asset_id: a for a in manifest.assets}
    assets_root = Path(assets_dir).expanduser().resolve() if assets_dir is not None else None

    for asset_id in referenced_asset_ids:
        if asset_id in by_id:
            entry = by_id[asset_id]
            if entry.kind not in ("image", "video"):
                raise StoryboardCompileError(
                    f"ASSET_KIND_INVALID: media_stage asset_id={asset_id!r} has non-visual kind={entry.kind!r}; expected 'image' or 'video'.",
                    field="asset_id",
                )
            if assets_root is not None:
                norm_entry_path = entry.path.replace("\\", "/")
                candidates: List[Path] = [assets_root.parent / entry.path]
                if norm_entry_path.startswith("assets/"):
                    rel_under_assets = norm_entry_path[len("assets/"):]
                    if rel_under_assets:
                        candidates.append(assets_root / rel_under_assets)
                else:
                    candidates.append(assets_root / entry.path)
                resolved_ok: Optional[Path] = None
                for raw_cand in candidates:
                    try:
                        cand = raw_cand.resolve()
                    except (OSError, ValueError) as exc:
                        raise StoryboardCompileError(
                            f"ASSET_PATH_INVALID: asset_id={asset_id!r} path={entry.path!r}: {exc}",
                            field="asset_id",
                        ) from exc
                    if cand.is_file():
                        if assets_root not in cand.parents:
                            raise StoryboardCompileError(
                                f"ASSET_PATH_ESCAPE: asset_id={asset_id!r} resolves outside assets_dir ({assets_root}).",
                                field="asset_id",
                            )
                        resolved_ok = cand
                        break
                if resolved_ok is None:
                    raise StoryboardCompileError(
                        f"ASSET_FILE_MISSING: asset_id={asset_id!r} path={entry.path!r} not found under {assets_root}",
                        field="asset_id",
                    )
                if entry.sha256 is not None:
                    actual_sha = sha256_file(resolved_ok)
                    if actual_sha.lower() != entry.sha256.lower():
                        raise StoryboardCompileError(
                            f"ASSET_HASH_MISMATCH: asset_id={asset_id!r} path={entry.path!r} "
                            f"expected sha256={entry.sha256}, got {actual_sha}.",
                            field="asset_id",
                        )
            continue

        # Not in manifest yet: check local assets_dir for auto-registration as `unknown` license
        if assets_root is not None and assets_root.exists() and assets_root.is_dir():
            matched_file: Optional[Path] = None
            direct = (assets_root / asset_id).resolve()
            if direct.is_file() and assets_root in direct.parents:
                matched_file = direct
            else:
                for ext in sorted(_IMAGE_EXTS | _VIDEO_EXTS):
                    cand = (assets_root / f"{asset_id}{ext}").resolve()
                    if cand.is_file() and assets_root in cand.parents:
                        matched_file = cand
                        break
            if matched_file is not None:
                rel_path = f"assets/{matched_file.relative_to(assets_root).as_posix()}"
                try:
                    new_entry = AssetManifestEntry(
                        asset_id=asset_id,
                        kind=_infer_asset_kind(rel_path),
                        path=rel_path,
                        license=AssetLicenseType.UNKNOWN,
                        sha256=sha256_file(matched_file),
                        source_note="Auto-discovered from local assets/ without declared license",
                    )
                except Exception as exc:
                    raise StoryboardCompileError(
                        f"ASSET_ID_INVALID: media_stage asset_id={asset_id!r} failed validation: {exc}",
                        field="asset_id",
                    ) from exc
                manifest.assets.append(new_entry)
                by_id[asset_id] = new_entry
                continue

        raise StoryboardCompileError(
            f"ASSET_NOT_DECLARED: media_stage references undeclared asset_id={asset_id!r}. "
            "Add it to asset_manifest.json or place it in assets/.",
            field="asset_id",
        )

    try:
        license_warnings = manifest.validate_for_export(prod=prod)
    except ValueError as exc:
        raise StoryboardCompileError(str(exc), field="asset_license") from exc

    return manifest.model_dump(mode="json"), license_warnings


def compile_storyboard_yaml(
    yaml_text: str,
    *,
    script_compiled: Dict[str, Any],
    job_id: str,
    source_text: Optional[str] = None,
    style_profile_dir: Optional[Path | str] = None,
    cli_style_overrides: Optional[Dict[str, Any]] = None,
    theme_id: Optional[str] = None,
    design_md_path: Optional[Path | str] = None,
    assets_dir: Optional[Path | str] = None,
    asset_manifest_data: Optional[Dict[str, Any]] = None,
    prod: bool = False,
    auto_repair: bool = False,
    llm_client: Optional[OpenAICompatClient] = None,
    max_repair_retries: int = MAX_AUTO_REPAIR_RETRIES,
    source_path: Optional[Path | str] = None,
    save_backup: bool = True,
    strict_diversity: bool = False,
) -> Tuple[StoryboardCompileResult, str]:
    """Compile `03_storyboard.yaml` string with full gates and transactional `ruamel.yaml` Auto-Repair."""
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string.")
    if isinstance(max_repair_retries, bool) or not isinstance(max_repair_retries, int) or max_repair_retries < 0:
        raise ValueError(f"max_repair_retries must be a non-negative integer, got {max_repair_retries!r}")

    style_cfg = resolve_script_style_config(
        profile_dir=style_profile_dir,
        cli_overrides=cli_style_overrides,
    )
    _design_text, design_sha256 = load_design_spec(
        design_md_path=design_md_path,
        style_profile_dir=style_profile_dir,
    )

    # Index script beats by composite key `(chapter_id, beat_id)`
    script_chapters = script_compiled.get("chapters")
    if not isinstance(script_chapters, list) or not script_chapters:
        raise StoryboardCompileError(
            "Invalid 02_script_compiled.json: missing non-empty 'chapters' list.",
            field="script_compiled",
        )
    script_beat_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    script_order: List[Tuple[str, str]] = []
    corpus_parts: List[str] = []
    if source_text is not None:
        corpus_parts.append(source_text)
    for ch in script_chapters:
        ch_id = str(ch["chapter_id"])
        for b in ch.get("beats") or []:
            b_id = str(b["beat_id"])
            key = (ch_id, b_id)
            if key in script_beat_map:
                raise StoryboardCompileError(
                    f"Duplicate beat key {key} in 02_script_compiled.json.",
                    chapter_id=ch_id,
                    beat_id=b_id,
                )
            script_beat_map[key] = b
            script_order.append(key)
            if source_text is None:
                corpus_parts.append(str(b.get("display", "")))
                corpus_parts.append(str(b.get("spoken", "")))
    normalized_corpus = normalize_for_quote_match("\n".join(corpus_parts))

    leading_boms = len(yaml_text) - len(yaml_text.lstrip("\ufeff"))
    newline = "\r\n" if "\r\n" in yaml_text else "\n"
    yml, doc = _parse_storyboard_yaml_rt(yaml_text)

    raw_chapters = doc.get("chapters")
    if not isinstance(raw_chapters, list) or not raw_chapters:
        raise StoryboardCompileError(
            "03_storyboard.yaml must contain a non-empty 'chapters' list.",
            field="chapters",
        )

    # Pass 1: Strict structural & composite-key `(chXX, bXX)` binding check (fail-fast missing/orphan)
    sb_keys: List[Tuple[str, str]] = []
    seen_ch_ids: Set[str] = set()
    seen_beat_keys: Set[Tuple[str, str]] = set()
    seen_node_ids: Set[int] = set()
    for ch_idx, raw_ch in enumerate(raw_chapters):
        if not isinstance(raw_ch, dict):
            raise StoryboardCompileError(
                f"chapters[{ch_idx}] must be a mapping.",
                field="chapters",
            )
        raw_ch_id = raw_ch.get("chapter_id")
        if isinstance(raw_ch_id, bool) or not isinstance(raw_ch_id, str) or not raw_ch_id.strip():
            raise StoryboardCompileError(f"chapters[{ch_idx}] invalid or missing chapter_id: {raw_ch_id!r}.", field="chapter_id")
        ch_id = raw_ch_id.strip()
        if ch_id in seen_ch_ids:
            raise StoryboardCompileError(f"Duplicate chapter_id {ch_id!r} in 03_storyboard.yaml.", chapter_id=ch_id)
        seen_ch_ids.add(ch_id)

        raw_beats = raw_ch.get("beats")
        if not isinstance(raw_beats, list) or not raw_beats:
            raise StoryboardCompileError(
                f"Chapter {ch_id!r} in 03_storyboard.yaml must have a non-empty 'beats' list.",
                chapter_id=ch_id,
                field="beats",
            )
        for b_idx, raw_b in enumerate(raw_beats):
            if not isinstance(raw_b, dict):
                raise StoryboardCompileError(
                    f"chapters[{ch_idx}].beats[{b_idx}] must be a mapping.",
                    chapter_id=ch_id,
                    field="beats",
                )
            def _check_nested_aliases(node: Any) -> None:
                if isinstance(node, (dict, list)):
                    nid = id(node)
                    if nid in seen_node_ids:
                        raise StoryboardCompileError(
                            f"YAML anchor/alias sharing beat or nested payload node detected at chapters[{ch_idx}].beats[{b_idx}]; "
                            "each beat and nested payload container must be independent.",
                            chapter_id=ch_id,
                            field="yaml",
                        )
                    seen_node_ids.add(nid)
                    if isinstance(node, dict):
                        for child in node.values():
                            _check_nested_aliases(child)
                    else:
                        for child in node:
                            _check_nested_aliases(child)

            _check_nested_aliases(raw_b)

            if "chapter_id" in raw_b and raw_b["chapter_id"] is not None:
                raw_b_ch = raw_b["chapter_id"]
                if isinstance(raw_b_ch, bool) or not isinstance(raw_b_ch, str) or raw_b_ch.strip() != ch_id:
                    raise StoryboardCompileError(
                        f"Beat chapter_id mismatch or invalid type: beat declares {raw_b_ch!r} inside chapter {ch_id!r}.",
                        chapter_id=ch_id,
                        beat_id=str(raw_b.get("beat_id") or ""),
                        field="chapter_id",
                    )
            raw_b_id = raw_b.get("beat_id")
            if isinstance(raw_b_id, bool) or not isinstance(raw_b_id, str) or not raw_b_id.strip():
                raise StoryboardCompileError(
                    f"chapters[{ch_idx}].beats[{b_idx}] invalid or missing beat_id: {raw_b_id!r}.",
                    chapter_id=ch_id,
                    field="beat_id",
                )
            b_id = raw_b_id.strip()
            key = (ch_id, b_id)
            if key in seen_beat_keys:
                raise StoryboardCompileError(
                    f"Duplicate storyboard beat {key} in 03_storyboard.yaml.",
                    chapter_id=ch_id,
                    beat_id=b_id,
                )
            seen_beat_keys.add(key)
            sb_keys.append(key)

    missing_beats = [k for k in script_order if k not in seen_beat_keys]
    orphan_beats = [k for k in sb_keys if k not in script_beat_map]
    if missing_beats or orphan_beats:
        parts_msg: List[str] = []
        if missing_beats:
            parts_msg.append(f"missing={missing_beats}")
        if orphan_beats:
            parts_msg.append(f"orphan={orphan_beats}")
        raise StoryboardCompileError(
            f"BEAT_BINDING_MISMATCH between 02_script_compiled.json and 03_storyboard.yaml: "
            + ", ".join(parts_msg),
            field="beat_binding",
        )
    if sb_keys != script_order:
        raise StoryboardCompileError(
            f"BEAT_ORDER_MISMATCH: 03_storyboard.yaml beat order {sb_keys} does not match "
            f"02_script_compiled.json order {script_order}.",
            field="beat_binding",
        )

    def _resolve_theme_id(raw_val: Any, *, field_name: str, fallback: str, ch_id_ctx: Optional[str] = None) -> str:
        if raw_val is None:
            return fallback
        if isinstance(raw_val, bool) or not isinstance(raw_val, str) or not raw_val.strip() or any(ord(c) < 32 or ord(c) == 127 for c in raw_val):
            raise StoryboardCompileError(
                f"INVALID_THEME_ID: {field_name} must be a non-empty single-line string, got {raw_val!r}.",
                chapter_id=ch_id_ctx,
                field="theme_id",
                repairable=False,
            )
        return raw_val.strip()

    # Pass 2: Validate every Beat (with transactional in-memory ruamel.yaml Auto-Repair on failure)
    cli_theme = _resolve_theme_id(theme_id, field_name="cli.theme_id", fallback="") if theme_id is not None else None
    doc_theme = _resolve_theme_id(doc.get("theme_id"), field_name="storyboard.theme_id", fallback="editorial_light")
    default_theme = cli_theme if cli_theme is not None else doc_theme
    warnings: List[str] = list(style_cfg.warnings)
    repaired_beats: List[str] = []
    compiled_chapters: List[Dict[str, Any]] = []
    referenced_asset_ids: List[str] = []
    total_data_charts = 0
    illustrative_charts = 0

    for raw_ch in raw_chapters:
        ch_id = str(raw_ch["chapter_id"]).strip()
        raw_ch_theme = _resolve_theme_id(
            raw_ch.get("theme_id"),
            field_name=f"chapters[{ch_id}].theme_id",
            fallback=default_theme,
            ch_id_ctx=ch_id,
        )
        ch_theme = cli_theme if cli_theme is not None else raw_ch_theme
        ch_compiled_beats: List[Dict[str, Any]] = []

        for raw_b in raw_ch["beats"]:
            b_id = str(raw_b["beat_id"]).strip()
            script_b = script_beat_map[(ch_id, b_id)]
            beat_spoken = str(script_b.get("spoken", ""))
            beat_display = str(script_b.get("display", ""))
            proper_nouns = [
                str(ov["target"])
                for ov in (script_b.get("pron_overrides") or [])
                if isinstance(ov, dict) and ov.get("target")
            ]

            attempts = 0
            while True:
                plain_beat = _to_plain_data(raw_b)
                try:
                    validated_beat = _validate_single_beat_payload(
                        plain_beat,
                        chapter_id=ch_id,
                        beat_id=b_id,
                        beat_spoken=beat_spoken,
                        proper_nouns=proper_nouns,
                        normalized_corpus=normalized_corpus,
                    )
                    break
                except StoryboardCompileError as exc:
                    raw_prot = raw_b.get("protected", False)
                    if not isinstance(raw_prot, bool):
                        raise StoryboardCompileError(
                            f"INVALID_BEAT_FIELD ({ch_id}, {b_id}): 'protected' must be a strict boolean, got {raw_prot!r}",
                            chapter_id=ch_id,
                            beat_id=b_id,
                            field="protected",
                            repairable=False,
                        ) from exc
                    raw_appr = raw_b.get("approved", False)
                    if not isinstance(raw_appr, bool):
                        raise StoryboardCompileError(
                            f"INVALID_BEAT_FIELD ({ch_id}, {b_id}): 'approved' must be a strict boolean, got {raw_appr!r}",
                            chapter_id=ch_id,
                            beat_id=b_id,
                            field="approved",
                            repairable=False,
                        ) from exc
                    is_protected = raw_prot is True
                    if is_protected and auto_repair and llm_client is not None:
                        raise StoryboardCompileError(
                            f"PROTECTED_BEAT_MODIFICATION_BLOCKED ({ch_id}, {b_id}): "
                            f"beat is marked protected=true and cannot be auto-repaired ({exc}).",
                            chapter_id=ch_id,
                            beat_id=b_id,
                            field="protected",
                            repairable=False,
                        ) from exc
                    can_repair = (
                        auto_repair
                        and llm_client is not None
                        and exc.repairable
                        and not is_protected
                        and attempts < max_repair_retries
                    )
                    if not can_repair:
                        raise

                    last_reason = str(exc)
                    repaired_ok = False
                    while attempts < max_repair_retries:
                        attempts += 1
                        cur_payload = _to_plain_data(raw_b.get("payload") or {})
                        if not isinstance(cur_payload, dict):
                            cur_payload = {}
                        try:
                            new_payload = _request_llm_storyboard_repair(
                                llm_client,
                                chapter_id=ch_id,
                                beat_id=b_id,
                                current_payload=cur_payload,
                                beat_display=beat_display,
                                beat_spoken=beat_spoken,
                                reason=last_reason,
                            )
                        except ValueError as repair_exc:
                            last_reason = str(repair_exc)
                            if attempts >= max_repair_retries:
                                raise StoryboardCompileError(
                                    f"Auto-repair failed at ({ch_id}, {b_id}): {repair_exc}",
                                    chapter_id=ch_id,
                                    beat_id=b_id,
                                    field="payload",
                                ) from repair_exc
                            continue

                        # Patch ruamel.yaml AST in-place to preserve all comments
                        if isinstance(raw_b.get("payload"), dict):
                            _patch_rt_mapping_in_place(raw_b["payload"], new_payload)
                        else:
                            raw_b["payload"] = new_payload
                        key_str = f"{ch_id}/{b_id}"
                        if key_str not in repaired_beats:
                            repaired_beats.append(key_str)
                        repaired_ok = True
                        break
                    if not repaired_ok:
                        raise

            payload_dict = validated_beat["payload"]
            if payload_dict["primitive"] == PrimitiveType.DATA_CHART.value:
                total_data_charts += 1
                if payload_dict.get("is_illustrative"):
                    illustrative_charts += 1
            elif payload_dict["primitive"] == PrimitiveType.MEDIA_STAGE.value:
                referenced_asset_ids.append(str(payload_dict["asset_id"]))

            ch_compiled_beats.append(validated_beat)

        v_hash = _compute_chapter_visual_hash(
            chapter_id=ch_id,
            theme_id=ch_theme,
            effective_visual_change_s=style_cfg.effective_visual_change_s,
            design_sha256=design_sha256,
            beats=ch_compiled_beats,
        )
        compiled_chapters.append(
            {
                "chapter_id": ch_id,
                "visual_hash": v_hash,
                "theme_id": ch_theme,
                "beats": ch_compiled_beats,
            }
        )

    # Illustrative chart ratio warning formula
    warnings.extend(validate_layout_diversity(compiled_chapters, strict=strict_diversity))
    illustrative_ratio = (illustrative_charts / total_data_charts) if total_data_charts > 0 else 0.0
    if total_data_charts >= ILLUSTRATIVE_WARN_MIN_CHARTS and illustrative_ratio > ILLUSTRATIVE_WARN_RATIO + 1e-12:
        warnings.append(
            f"ILLUSTRATIVE_CHART_RATIO_HIGH: {illustrative_charts}/{total_data_charts} "
            f"({illustrative_ratio:.1%}) exceeds 25% threshold"
        )

    # Asset manifest & license gate (--prod blocks unknown, --preview warns)
    manifest_out, license_warnings = _resolve_and_validate_asset_manifest(
        job_id=job_id.strip(),
        referenced_asset_ids=referenced_asset_ids,
        asset_manifest_data=asset_manifest_data,
        assets_dir=assets_dir,
        prod=prod,
    )
    warnings.extend(license_warnings)

    # Serialize final YAML text if modified by Auto-Repair, then compute source_sha256
    final_yaml = _dump_storyboard_yaml_rt(yml, doc, leading_boms=leading_boms, newline=newline) if repaired_beats else yaml_text
    source_sha256 = sha256_bytes(final_yaml.encode("utf-8"))

    artifact_dict: Dict[str, Any] = {
        "schema_version": "1.0",
        "job_id": job_id.strip(),
        "source_sha256": source_sha256,
        "chapters": compiled_chapters,
        "illustrative_chart_ratio": round(illustrative_ratio, 6),
        "warnings": warnings,
    }
    validated_artifact = StoryboardCompiledArtifact.model_validate(artifact_dict)
    artifact_dict = validated_artifact.model_dump(mode="json")

    # Transactional write-back: ONLY after full pass
    if source_path is not None and repaired_beats and final_yaml != yaml_text:
        src_p = Path(source_path)
        if save_backup:
            atomic_write_text(src_p.with_suffix(src_p.suffix + ".bak"), yaml_text)
        atomic_write_text(src_p, final_yaml)

    return (
        StoryboardCompileResult(
            artifact=artifact_dict,
            style_config=style_cfg,
            repaired_beats=repaired_beats,
            warnings=warnings,
            asset_manifest=manifest_out,
        ),
        final_yaml,
    )


def compile_storyboard_file(
    storyboard_yaml_path: Path | str,
    *,
    script_compiled_path: Optional[Path | str] = None,
    output_path: Optional[Path | str] = None,
    job_id: Optional[str] = None,
    source_doc_path: Optional[Path | str] = None,
    style_profile_dir: Optional[Path | str] = None,
    cli_style_overrides: Optional[Dict[str, Any]] = None,
    theme_id: Optional[str] = None,
    design_md_path: Optional[Path | str] = None,
    assets_dir: Optional[Path | str] = None,
    asset_manifest_path: Optional[Path | str] = None,
    prod: bool = False,
    auto_repair: bool = False,
    llm_client: Optional[OpenAICompatClient] = None,
    max_repair_retries: int = MAX_AUTO_REPAIR_RETRIES,
    save_backup: bool = True,
    strict_diversity: bool = False,
) -> StoryboardCompileResult:
    """Read `03_storyboard.yaml` + `02_script_compiled.json`, compile & write JSON atomically."""
    src = Path(storyboard_yaml_path)
    if not src.exists():
        raise FileNotFoundError(f"Storyboard YAML file not found: {src}")

    sc_path = Path(script_compiled_path) if script_compiled_path is not None else src.with_name("02_script_compiled.json")
    if not sc_path.exists():
        raise FileNotFoundError(f"Compiled script JSON not found: {sc_path}")
    script_compiled = json.loads(sc_path.read_text(encoding="utf-8"))

    resolved_job_id = job_id if job_id is not None else str(script_compiled.get("job_id") or src.parent.name or "default_job")
    out = Path(output_path) if output_path is not None else src.with_name("03_storyboard_compiled.json")

    source_text: Optional[str] = None
    if source_doc_path is not None:
        sd = Path(source_doc_path)
        if not sd.exists():
            raise FileNotFoundError(f"Source document not found: {sd}")
        source_text = sd.read_text(encoding="utf-8")

    resolved_assets_dir = Path(assets_dir) if assets_dir is not None else (src.parent / "assets")
    am_path = Path(asset_manifest_path) if asset_manifest_path is not None else src.with_name("asset_manifest.json")
    am_data: Optional[Dict[str, Any]] = None
    if am_path.exists():
        am_data = json.loads(am_path.read_text(encoding="utf-8"))

    yaml_text = src.read_bytes().decode("utf-8")
    result, _final_yaml = compile_storyboard_yaml(
        yaml_text,
        script_compiled=script_compiled,
        job_id=resolved_job_id,
        source_text=source_text,
        style_profile_dir=style_profile_dir,
        cli_style_overrides=cli_style_overrides,
        theme_id=theme_id,
        design_md_path=design_md_path,
        assets_dir=resolved_assets_dir,
        asset_manifest_data=am_data,
        prod=prod,
        auto_repair=auto_repair,
        llm_client=llm_client,
        max_repair_retries=max_repair_retries,
        source_path=src,
        save_backup=save_backup,
        strict_diversity=strict_diversity,
    )
    atomic_write_json(out, result.artifact)
    result.output_path = out
    if result.asset_manifest is not None:
        atomic_write_json(am_path, result.asset_manifest)
        result.asset_manifest_path = am_path
    return result


def generate_storyboard_draft(
    script_compiled: Dict[str, Any],
    *,
    llm_client: OpenAICompatClient,
    style_profile_dir: Optional[Path | str] = None,
    design_md_path: Optional[Path | str] = None,
    theme_id: str = "editorial_light",
) -> str:
    """Generate an initial human-editable `03_storyboard.yaml` draft from `02_script_compiled.json`."""
    design_text, _ = load_design_spec(design_md_path=design_md_path, style_profile_dir=style_profile_dir)
    chapters_summary = [
        {
            "chapter_id": ch["chapter_id"],
            "title": ch.get("title", ""),
            "beats": [
                {"beat_id": b["beat_id"], "display": b["display"], "est_dur_ms": b.get("est_dur_ms")}
                for b in ch.get("beats", [])
            ],
        }
        for ch in script_compiled.get("chapters", [])
    ]
    system_prompt = (
        "你是泛科普视频视觉分镜设计师。请严格按设计规范输出合法 YAML（`03_storyboard.yaml`），"
        "顶层包含 `theme_id` 与 `chapters` 列表，每条 Beat 以 `(chapter_id, beat_id)` 与脚本一一对应。\n"
        "可用原语：`editorial_card`、`timeline_cycle`、`split_compare`、`data_chart`、`evidence_doc`、`media_stage`。\n"
        "严禁超过各原语字数上限；`editorial_card`/`split_compare` 要点与口播 3-gram 重合率必须 <= 60%；"
        "`data_chart` 必须逐句填写 `source_quotes` 或标 `is_illustrative: true`。只输出 YAML 正文。"
    )
    user_prompt = (
        f"主题风格：{theme_id}\n"
        f"设计规范摘要：\n{design_text[:1500]}\n\n"
        f"脚本章节与 Beat：\n{json.dumps(chapters_summary, ensure_ascii=False, indent=2)}\n"
    )
    resp = llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        operation="s3_generate_storyboard_draft",
        category="llm",
        temperature=0.35,
        max_tokens=4096,
    )
    draft = resp.content.strip()
    if draft.startswith("```"):
        lines = [ln for ln in draft.splitlines() if not ln.strip().startswith("```")]
        draft = "\n".join(lines).strip()
    return draft + "\n"


def add_compile_storyboard_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "compile-storyboard",
        help="Compile Stage 3 `03_storyboard.yaml` -> `03_storyboard_compiled.json` with anti-hallucination & dedup gates",
    )
    p.add_argument("storyboard_yaml", type=str, help="Path to 03_storyboard.yaml")
    p.add_argument("--script-compiled", type=str, default=None, help="Path to 02_script_compiled.json (default: sibling)")
    p.add_argument("-o", "--output", type=str, default=None, help="Output JSON path (default: 03_storyboard_compiled.json)")
    p.add_argument("--job-id", type=str, default=None, help="Explicit job_id")
    p.add_argument("--source", type=str, default=None, help="Optional raw source text/markdown for data_chart grounding")
    p.add_argument("--style-profile", type=str, default=None, help="Optional --style-profile directory")
    p.add_argument("--min-visual-change-s", type=float, default=None, help="Override visual change interval (clamped >= 3.5s)")
    p.add_argument("--theme-id", type=str, default=None, help="Override chapter theme_id")
    p.add_argument("--design-md", type=str, default=None, help="Optional custom DESIGN.md path")
    p.add_argument("--assets-dir", type=str, default=None, help="Local project assets/ directory")
    p.add_argument("--asset-manifest", type=str, default=None, help="Path to asset_manifest.json")
    p.add_argument("--prod", action="store_true", help="Production mode: block unknown-license assets")
    p.add_argument("--auto-repair", action="store_true", help="Auto-repair failing beats via LLM with ruamel.yaml comment preservation")
    p.add_argument(
        "--max-repair-retries",
        type=int,
        default=MAX_AUTO_REPAIR_RETRIES,
        help=f"Max LLM auto-repair retries per beat (default: {MAX_AUTO_REPAIR_RETRIES})",
    )
    p.add_argument("--no-backup", action="store_true", help="Skip creating .bak backup when --auto-repair modifies 03_storyboard.yaml")
    p.add_argument("--strict-diversity", action="store_true", help="Fail-fast on layout monotony (>50%% single primitive or >=3 consecutive repeats)")
    p.add_argument("--max-cost-usd", type=float, default=None, help="Hard USD budget circuit breaker for --auto-repair LLM calls")
    p.add_argument("--json", action="store_true", help="Print compiled storyboard summary as JSON")
    p.set_defaults(func=_cmd_compile_storyboard)


def _cmd_compile_storyboard(args: argparse.Namespace) -> int:
    cli_overrides: Dict[str, Any] = {}
    if args.min_visual_change_s is not None:
        cli_overrides["estimated_visual_change_s"] = args.min_visual_change_s
    try:
        cost_guard = CostGuard(max_cost_usd=args.max_cost_usd) if args.max_cost_usd is not None else None
        llm_client = (
            OpenAICompatClient(
                model=(os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"),
                cost_guard=cost_guard,
            )
            if args.auto_repair
            else None
        )
        res = compile_storyboard_file(
            args.storyboard_yaml,
            script_compiled_path=args.script_compiled,
            output_path=args.output,
            job_id=args.job_id,
            source_doc_path=args.source,
            style_profile_dir=args.style_profile,
            cli_style_overrides=cli_overrides,
            theme_id=args.theme_id,
            design_md_path=args.design_md,
            assets_dir=args.assets_dir,
            asset_manifest_path=args.asset_manifest,
            prod=args.prod,
            auto_repair=args.auto_repair,
            llm_client=llm_client,
            max_repair_retries=args.max_repair_retries,
            save_backup=not args.no_backup,
            strict_diversity=bool(args.strict_diversity),
        )
    except (StoryboardCompileError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "output_path": str(res.output_path),
                    "source_sha256": res.artifact["source_sha256"],
                    "chapters": [
                        {
                            "chapter_id": ch["chapter_id"],
                            "visual_hash": ch["visual_hash"],
                            "theme_id": ch["theme_id"],
                            "beat_count": len(ch["beats"]),
                        }
                        for ch in res.artifact["chapters"]
                    ],
                    "illustrative_chart_ratio": res.artifact["illustrative_chart_ratio"],
                    "repaired_beats": res.repaired_beats,
                    "asset_manifest_path": str(res.asset_manifest_path) if res.asset_manifest_path else None,
                    "warnings": res.warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Compiled {len(res.artifact['chapters'])} chapter(s) -> {res.output_path}")
        if res.repaired_beats:
            print(f"Auto-repaired beats: {', '.join(res.repaired_beats)}")
        for w in res.warnings:
            print(f"WARN: {w}")
    return 0
