"""Stage 2 Script Generator & Deterministic Compiler (`02_script.md` -> `02_script_compiled.json`).

Implements M1-1 acceptance criteria (Blueprint v3.4 & Task Book v2.4):
1. Optional `--style-profile <dir>` slot with strict precedence: `CLI > --style-profile > default`
   and `effective_visual_change_s >= 3.5s` floor clamping.
2. Human-editable `02_script.md` parser (`## Chapter [ch01]` + `### Beat [b01]`) with composite
   key `(ch01, b01)` binding, multi-line HTML comment awareness, BOM handling, and full-file
   strict syntax validation.
3. Deterministic Chinese TN + `{{say:orig|spoken}}` + 3-layer polyphones (`polyphones.yaml`,
   inline `{{pron:...}}`, Layer-3 review list) with strict `len(target) == len(syllables)` and
   ZERO provider-specific tags in `02_script_compiled.json`.
4. Beat duration gate (`>= 3.5s` at `4.8 chars/s` default) supporting `--allow-fast-beat`,
   beat-level `<!-- allow_fast: true -->`, or transactional comment-preserving single-Beat
   Auto-Repair (`max_retries=2`, optional `.bak` backup, atomic write-back only on full pass
   + recomputed `source_sha256`).
5. Per-chapter `audio_hash` (strictly dependent on `spoken`, `pron_overrides`, `voice_id`, `speed`)
   and 3-second human-auditable TN expansion summary printout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.core.storage import atomic_write_json, atomic_write_text, canonical_json_hash, sha256_bytes
from backend.core.tn import (
    CompiledBeatScript,
    PronOverride,
    compile_beat_text,
    count_spoken_chars,
    detect_review_polyphones,
    format_tn_summary,
    load_polyphone_lexicon,
)
from backend.core.telemetry import CostGuard
from backend.providers.llm.openai_compat import OpenAICompatClient

MIN_VISUAL_CHANGE_S = 3.5
DEFAULT_CHARS_PER_SEC = 4.8
DEFAULT_MAX_BEAT_CHARS = 120
MAX_AUTO_REPAIR_RETRIES = 2

_CHAPTER_HEADING_RE = re.compile(r"^##\s+Chapter\s+\[(ch\d{2,})\](?:\s*[:：\-—]?\s*(.*))?$", re.IGNORECASE)
_BEAT_HEADING_RE = re.compile(r"^###\s+Beat\s+\[(b\d{2,})\](?:\s*(.*))?$", re.IGNORECASE)
_CHAPTER_PREFIX_RE = re.compile(r"^##\s+chapter\b", re.IGNORECASE)
_BEAT_PREFIX_RE = re.compile(r"^###\s+beat\b", re.IGNORECASE)
_HTML_COMMENT_INLINE_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ALLOW_FAST_DIRECTIVE_RE = re.compile(r"(?i)(?:allow_fast\s*[:=]\s*true|\[allow_fast\])")
_FORBIDDEN_PROVIDER_TAG_RE = re.compile(
    r"<\|phoneme_(?:start|end)\|>|<\s*/?\s*(?:phoneme|speak)\b",
    re.IGNORECASE,
)
_INLINE_OVERRIDE_TAG_RE = re.compile(r"(?<!\{)\{\{(?:say|pron):[^|{}]+\|[^|{}]+(?:\|[^|{}]+)?\}\}(?!\})")


class ScriptCompileError(ValueError):
    """Structured Stage 2 compilation or gate violation error."""

    def __init__(
        self,
        message: str,
        *,
        chapter_id: Optional[str] = None,
        beat_id: Optional[str] = None,
        field: Optional[str] = None,
        line_no: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.chapter_id = chapter_id
        self.beat_id = beat_id
        self.field = field
        self.line_no = line_no


@dataclass(frozen=True)
class ResolvedStyleConfig:
    profile_name: str = "default"
    target_chars_per_sec: float = DEFAULT_CHARS_PER_SEC
    estimated_visual_change_s: float = 4.5
    effective_visual_change_s: float = 4.5
    rhythm_clamped_to_floor: bool = False
    hook_style: Optional[str] = None
    max_beat_chars: int = DEFAULT_MAX_BEAT_CHARS
    warnings: Tuple[str, ...] = ()
    has_explicit_visual_change_s: bool = False


@dataclass
class ParsedBeat:
    chapter_id: str
    beat_id: str
    heading_line_no: int  # 1-indexed
    body_start_idx: int  # 0-indexed line index right after heading
    body_end_idx: int  # 0-indexed exclusive line index
    raw_body_lines: List[str]
    raw_text: str
    allow_fast: bool = False
    heading_opens_comment: bool = False


@dataclass
class ParsedChapter:
    chapter_id: str
    title: str
    heading_line_no: int
    beats: List[ParsedBeat] = field(default_factory=list)


@dataclass
class ScriptCompileResult:
    artifact: Dict[str, Any]
    tn_summary: str
    style_config: ResolvedStyleConfig
    repaired_beats: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    output_path: Optional[Path] = None


def _parse_flat_yaml_mapping(text: str, *, source_name: str = "<yaml>") -> Dict[str, Any]:
    """Load simple YAML mapping via PyYAML when available, else stdlib scalar parser."""
    try:
        import yaml  # type: ignore

        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML in {source_name}: {exc}") from exc
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML root in {source_name} must be a mapping, got {type(loaded).__name__}.")
        return loaded
    except ImportError:
        out: Dict[str, Any] = {}
        for raw_line in re.split(r"\r?\n", text):
            if raw_line[:1] in (" ", "\t"):
                continue
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            raw_v = v.strip()
            if not raw_v:
                continue
            if len(raw_v) >= 2 and raw_v[0] == '"' and raw_v[-1] == '"':
                try:
                    parsed_str = json.loads(raw_v)
                    out[k] = parsed_str if isinstance(parsed_str, str) else raw_v[1:-1]
                except Exception:
                    out[k] = raw_v[1:-1]
                continue
            if len(raw_v) >= 2 and raw_v[0] == "'" and raw_v[-1] == "'":
                out[k] = raw_v[1:-1].replace("''", "'")
                continue
            low = raw_v.lower()
            if low == "true":
                out[k] = True
            elif low == "false":
                out[k] = False
            else:
                try:
                    out[k] = int(raw_v)
                except ValueError:
                    try:
                        out[k] = float(raw_v)
                    except ValueError:
                        out[k] = raw_v
        return out


def load_style_profile(profile_dir: Optional[Path | str]) -> Dict[str, Any]:
    """Read optional `--style-profile <dir>` (`writing_style.yaml` + `visual_rhythm.yaml`)."""
    if profile_dir is None:
        return {}
    root = Path(profile_dir).expanduser()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Style profile directory not found: {root}")
    merged: Dict[str, Any] = {"profile_name": root.name}
    for fname in ("writing_style.yaml", "visual_rhythm.yaml"):
        fpath = root / fname
        if fpath.exists():
            merged.update(_parse_flat_yaml_mapping(fpath.read_text(encoding="utf-8"), source_name=str(fpath)))
    return merged


def _normalize_style_override_aliases(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Map legacy/editorial alias `target_beat_min_s` -> `estimated_visual_change_s`."""
    if not raw:
        return {}, False
    out = dict(raw)
    explicit = False
    if "target_beat_min_s" in out and out["target_beat_min_s"] is not None:
        alias_val = out.pop("target_beat_min_s")
        if isinstance(alias_val, bool):
            raise ValueError(f"target_beat_min_s must be numeric, not bool: {alias_val!r}")
        if out.get("estimated_visual_change_s") is None:
            out["estimated_visual_change_s"] = alias_val
        explicit = True
    if "estimated_visual_change_s" in out and out["estimated_visual_change_s"] is not None:
        explicit = True
    return out, explicit


def resolve_script_style_config(
    *,
    profile_dir: Optional[Path | str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> ResolvedStyleConfig:
    """Resolve style config with strict precedence: CLI > `--style-profile` > default."""
    raw_profile = load_style_profile(profile_dir) if profile_dir is not None else {}
    profile_overrides, prof_explicit = _normalize_style_override_aliases(raw_profile)
    cli_map, cli_explicit = _normalize_style_override_aliases(cli_overrides or {})
    has_explicit_visual_s = prof_explicit or cli_explicit

    try:
        from backend.schemas.common import merge_style_config

        cfg, warns = merge_style_config(
            profile_overrides=profile_overrides,
            cli_overrides=cli_map,
        )
        return ResolvedStyleConfig(
            profile_name=cfg.profile_name,
            target_chars_per_sec=cfg.target_chars_per_sec,
            estimated_visual_change_s=cfg.estimated_visual_change_s,
            effective_visual_change_s=cfg.effective_visual_change_s,
            rhythm_clamped_to_floor=cfg.rhythm_clamped_to_floor,
            hook_style=cfg.hook_style,
            max_beat_chars=cfg.max_beat_chars,
            warnings=tuple(warns),
            has_explicit_visual_change_s=has_explicit_visual_s,
        )
    except ImportError:
        base: Dict[str, Any] = {
            "profile_name": "default",
            "target_chars_per_sec": DEFAULT_CHARS_PER_SEC,
            "estimated_visual_change_s": 4.5,
            "effective_visual_change_s": 4.5,
            "rhythm_clamped_to_floor": False,
            "hook_style": None,
            "max_beat_chars": DEFAULT_MAX_BEAT_CHARS,
        }
        warns_list: List[str] = []
        for layer_name, layer in (("style_profile", profile_overrides), ("cli", cli_map)):
            for k, v in layer.items():
                if v is None or k not in base:
                    continue
                if k == "effective_visual_change_s":
                    warns_list.append(
                        f"DERIVED_FIELD_IGNORED ({layer_name}): effective_visual_change_s is derived"
                    )
                    continue
                base[k] = v

        raw_val = base["estimated_visual_change_s"]
        if isinstance(raw_val, bool):
            raise ValueError(f"estimated_visual_change_s must be numeric, not bool: {raw_val!r}")
        est_s = float(raw_val)
        if not math.isfinite(est_s) or est_s <= 0.0:
            raise ValueError(f"estimated_visual_change_s must be finite and > 0, got {est_s!r}")

        cps_raw = base["target_chars_per_sec"]
        if isinstance(cps_raw, bool):
            raise ValueError(f"target_chars_per_sec must be numeric, not bool: {cps_raw!r}")
        cps = float(cps_raw)
        if not math.isfinite(cps) or cps <= 1.0 or cps > 10.0:
            raise ValueError(f"target_chars_per_sec must be in (1.0, 10.0], got {cps!r}")

        if est_s < MIN_VISUAL_CHANGE_S:
            eff_s = MIN_VISUAL_CHANGE_S
            clamped = True
            warns_list.append(
                f"RHYTHM_CLAMPED_TO_FLOOR: estimated_visual_change_s={est_s}s clamped to {MIN_VISUAL_CHANGE_S}s"
            )
        else:
            eff_s = est_s
            clamped = False

        raw_max_chars = base["max_beat_chars"]
        if isinstance(raw_max_chars, bool) or not isinstance(raw_max_chars, int):
            raise ValueError(f"max_beat_chars must be an integer, got {raw_max_chars!r}")
        max_chars = raw_max_chars
        if max_chars < 17 or max_chars > 300:
            raise ValueError(f"max_beat_chars must be in [17, 300], got {max_chars}")

        return ResolvedStyleConfig(
            profile_name=str(base["profile_name"]),
            target_chars_per_sec=cps,
            estimated_visual_change_s=est_s,
            effective_visual_change_s=eff_s,
            rhythm_clamped_to_floor=clamped,
            hook_style=str(base["hook_style"]) if base["hook_style"] is not None else None,
            max_beat_chars=max_chars,
            warnings=tuple(warns_list),
            has_explicit_visual_change_s=has_explicit_visual_s,
        )


def _join_beat_lines(cleaned_lines: List[str]) -> str:
    """Join multi-line Beat text seamlessly for CJK, inserting a space across ASCII alnum boundaries."""
    if not cleaned_lines:
        return ""
    parts: List[str] = [cleaned_lines[0]]
    for nxt in cleaned_lines[1:]:
        prev = parts[-1]
        if prev and nxt and prev[-1].isascii() and prev[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
            parts.append(" ")
        parts.append(nxt)
    return "".join(parts)


def _extract_beat_text_and_flags(
    heading_extra: str,
    body_lines: List[str],
    *,
    heading_opens_comment: bool = False,
) -> Tuple[str, bool]:
    """Strip HTML comments from beat body lines while detecting `allow_fast: true` directives."""
    allow_fast = bool(_ALLOW_FAST_DIRECTIVE_RE.search(heading_extra or ""))
    raw_block = "\n".join(body_lines)
    if heading_opens_comment:
        open_idx = (heading_extra or "").rfind("<!--")
        prefix = heading_extra[open_idx:] if open_idx != -1 else "<!--"
        raw_block = f"{prefix}\n{raw_block}"
    for m in _HTML_COMMENT_INLINE_RE.finditer(raw_block):
        if _ALLOW_FAST_DIRECTIVE_RE.search(m.group(0)):
            allow_fast = True
    stripped_block = _HTML_COMMENT_INLINE_RE.sub("", raw_block)
    cleaned_lines = [ln.strip() for ln in stripped_block.splitlines() if ln.strip()]
    return _join_beat_lines(cleaned_lines), allow_fast


def _strip_comments_for_line_scan(line: str, in_comment: bool) -> Tuple[str, bool]:
    """Strip HTML comments from a single line while tracking multi-line `<!-- ... -->` state."""
    pos = 0
    out: List[str] = []
    n = len(line)
    while pos < n:
        if in_comment:
            end_idx = line.find("-->", pos)
            if end_idx == -1:
                return "".join(out), True
            pos = end_idx + 3
            in_comment = False
        else:
            start_idx = line.find("<!--", pos)
            if start_idx == -1:
                out.append(line[pos:])
                return "".join(out), False
            out.append(line[pos:start_idx])
            pos = start_idx + 4
            in_comment = True
    return "".join(out), in_comment


def parse_script_markdown(md_text: str) -> List[ParsedChapter]:
    """Parse `02_script.md` into Chapters & Beats with full-file strict syntax validation."""
    clean_md = md_text.lstrip("\ufeff")
    lines = clean_md.splitlines()
    chapters: List[ParsedChapter] = []
    seen_chapters: set[str] = set()
    current_ch: Optional[ParsedChapter] = None
    seen_beats: set[str] = set()

    open_beat_meta: Optional[Tuple[str, str, int, int, str, bool]] = None  # (ch_id, b_id, line_no, start_idx, extra, opens_comment)
    in_html_comment = False

    def _close_open_beat(end_idx: int) -> None:
        nonlocal open_beat_meta
        if open_beat_meta is None:
            return
        ch_id, b_id, h_line, start_idx, extra, opens_comment = open_beat_meta
        body_lines = lines[start_idx:end_idx]
        text, allow_fast = _extract_beat_text_and_flags(
            extra,
            body_lines,
            heading_opens_comment=opens_comment,
        )
        if not text:
            raise ScriptCompileError(
                f"Empty beat body at ({ch_id}, {b_id}) starting at line {h_line}.",
                chapter_id=ch_id,
                beat_id=b_id,
                field="text",
                line_no=h_line,
            )
        assert current_ch is not None
        current_ch.beats.append(
            ParsedBeat(
                chapter_id=ch_id,
                beat_id=b_id,
                heading_line_no=h_line,
                body_start_idx=start_idx,
                body_end_idx=end_idx,
                raw_body_lines=body_lines,
                raw_text=text,
                allow_fast=allow_fast,
                heading_opens_comment=opens_comment,
            )
        )
        open_beat_meta = None

    for idx, line in enumerate(lines):
        line_no = idx + 1
        visible_line, in_html_comment = _strip_comments_for_line_scan(line, in_html_comment)
        stripped = visible_line.strip()
        if not stripped:
            continue

        m_ch = _CHAPTER_HEADING_RE.match(stripped)
        if m_ch:
            _close_open_beat(idx)
            if current_ch is not None and not current_ch.beats:
                raise ScriptCompileError(
                    f"Chapter {current_ch.chapter_id} at line {current_ch.heading_line_no} contains no Beats.",
                    chapter_id=current_ch.chapter_id,
                    line_no=current_ch.heading_line_no,
                )
            ch_id = m_ch.group(1).lower()
            title = (m_ch.group(2) or "").strip()
            if ch_id in seen_chapters:
                raise ScriptCompileError(
                    f"Duplicate chapter ID {ch_id!r} at line {line_no}.",
                    chapter_id=ch_id,
                    line_no=line_no,
                )
            seen_chapters.add(ch_id)
            seen_beats = set()
            current_ch = ParsedChapter(chapter_id=ch_id, title=title, heading_line_no=line_no)
            chapters.append(current_ch)
            continue

        m_beat = _BEAT_HEADING_RE.match(stripped)
        if m_beat:
            if current_ch is None:
                raise ScriptCompileError(
                    f"Orphan Beat {m_beat.group(1)!r} at line {line_no} before any `## Chapter [chXX]` heading.",
                    beat_id=m_beat.group(1).lower(),
                    line_no=line_no,
                )
            _close_open_beat(idx)
            b_id = m_beat.group(1).lower()
            # Preserve inline heading-line directives like `### Beat [b01] <!-- allow_fast: true -->`
            extra = f"{(m_beat.group(2) or '').strip()} {line}".strip()
            if b_id in seen_beats:
                raise ScriptCompileError(
                    f"Duplicate beat ID {b_id!r} in chapter {current_ch.chapter_id!r} at line {line_no}.",
                    chapter_id=current_ch.chapter_id,
                    beat_id=b_id,
                    line_no=line_no,
                )
            seen_beats.add(b_id)
            open_beat_meta = (current_ch.chapter_id, b_id, line_no, idx + 1, extra, in_html_comment)
            continue

        if _CHAPTER_PREFIX_RE.match(stripped) and not m_ch:
            raise ScriptCompileError(
                f"Malformed Chapter heading at line {line_no}: {stripped!r}; expected `## Chapter [ch01] Title`.",
                line_no=line_no,
            )
        if _BEAT_PREFIX_RE.match(stripped) and not m_beat:
            raise ScriptCompileError(
                f"Malformed Beat heading at line {line_no}: {stripped!r}; expected `### Beat [b01]`.",
                chapter_id=current_ch.chapter_id if current_ch else None,
                line_no=line_no,
            )
        if current_ch is not None and open_beat_meta is None:
            raise ScriptCompileError(
                f"Stray content or malformed Beat heading inside Chapter {current_ch.chapter_id} "
                f"at line {line_no}: {stripped!r}; expected `### Beat [b01]` before narration text.",
                chapter_id=current_ch.chapter_id,
                line_no=line_no,
            )

    if in_html_comment:
        raise ScriptCompileError("Unclosed HTML comment (`<!--`) detected in 02_script.md.")
    _close_open_beat(len(lines))
    if current_ch is not None and not current_ch.beats:
        raise ScriptCompileError(
            f"Chapter {current_ch.chapter_id} at line {current_ch.heading_line_no} contains no Beats.",
            chapter_id=current_ch.chapter_id,
            line_no=current_ch.heading_line_no,
        )
    if not chapters:
        raise ScriptCompileError("No `## Chapter [chXX]` sections found in 02_script.md.")
    return chapters


def _validate_replacement_body(new_body_text: str) -> str:
    cleaned = new_body_text.strip()
    if not cleaned:
        raise ValueError("Replacement beat body text must not be empty.")
    if "<!--" in cleaned or "-->" in cleaned:
        raise ValueError("Replacement beat body text must not contain HTML comments (`<!-- ... -->`).")
    for ln in cleaned.splitlines():
        s = ln.strip()
        if _CHAPTER_HEADING_RE.match(s) or _BEAT_HEADING_RE.match(s) or _CHAPTER_PREFIX_RE.match(s) or _BEAT_PREFIX_RE.match(s):
            raise ValueError(f"Replacement beat body text must not inject headings: {s!r}")
    return cleaned


def patch_beat_in_markdown(
    md_text: str,
    *,
    chapter_id: str,
    beat_id: str,
    new_body_text: str,
) -> str:
    """Comment-preserving line-level patch replacing ONLY one Beat's spoken body lines.

    Preserves:
    - All `<!-- ... -->` comments (single-line, multi-line, or inline-started) inside and outside
      the target Beat
    - All headings, blank-line framing, BOM, CRLF/LF line endings, and every other Chapter/Beat
    """
    cleaned_new = _validate_replacement_body(new_body_text)
    has_bom = md_text.startswith("\ufeff")
    newline = "\r\n" if "\r\n" in md_text else "\n"
    body_md = md_text[1:] if has_bom else md_text

    chapters = parse_script_markdown(body_md)
    target: Optional[ParsedBeat] = None
    for ch in chapters:
        if ch.chapter_id == chapter_id:
            for b in ch.beats:
                if b.beat_id == beat_id:
                    target = b
                    break
    if target is None:
        raise ScriptCompileError(
            f"Cannot patch missing beat ({chapter_id}, {beat_id}).",
            chapter_id=chapter_id,
            beat_id=beat_id,
        )

    has_trailing_nl = body_md.endswith("\n") or body_md.endswith("\r\n")
    lines = body_md.splitlines()
    body_slice = lines[target.body_start_idx : target.body_end_idx]

    trailing_blanks: List[str] = []
    idx_end = len(body_slice)
    while idx_end > 0 and body_slice[idx_end - 1].strip() == "":
        trailing_blanks.insert(0, body_slice[idx_end - 1])
        idx_end -= 1

    raw_active_block = "\n".join(body_slice[:idx_end])
    preserved_comments: List[str] = []
    scan_block = raw_active_block
    if target.heading_opens_comment:
        close_idx = scan_block.find("-->")
        if close_idx != -1:
            closing_continuation = scan_block[: close_idx + 3]
            preserved_comments.extend(closing_continuation.splitlines())
            scan_block = scan_block[close_idx + 3 :]
    for cm in _HTML_COMMENT_INLINE_RE.findall(scan_block):
        preserved_comments.extend(cm.splitlines())

    new_body_lines = preserved_comments + cleaned_new.splitlines() + trailing_blanks
    updated_lines = lines[: target.body_start_idx] + new_body_lines + lines[target.body_end_idx :]
    result = newline.join(updated_lines)
    if has_trailing_nl:
        result += newline
    if has_bom:
        result = "\ufeff" + result
    return result


def estimate_beat_duration_ms(
    spoken_text: str,
    *,
    chars_per_sec: float = DEFAULT_CHARS_PER_SEC,
    speed: float = 1.0,
) -> int:
    """Estimate beat duration in ms from TN-expanded `spoken` text at calibrated speaking rate * speed."""
    if isinstance(chars_per_sec, bool) or not isinstance(chars_per_sec, (int, float)):
        raise ValueError(f"chars_per_sec must be numeric, got {chars_per_sec!r}")
    cps = float(chars_per_sec)
    if not math.isfinite(cps) or cps <= 0:
        raise ValueError(f"chars_per_sec must be finite and > 0, got {chars_per_sec!r}")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ValueError(f"speed must be numeric, got {speed!r}")
    speed_f = float(speed)
    if not math.isfinite(speed_f) or speed_f <= 0.0 or speed_f > 4.0:
        raise ValueError(f"speed must be finite and in (0.0, 4.0], got {speed!r}")
    effective_cps = cps * speed_f
    units = count_spoken_chars(spoken_text)
    if units == 0:
        return 0
    return max(1, round((units / effective_cps) * 1000))


def compute_chapter_audio_hash(
    *,
    chapter_id: str,
    beats: List[CompiledBeatScript],
    voice_id: str = "default",
    speed: float = 1.0,
) -> str:
    """Compute chapter `audio_hash` strictly from TTS-affecting fields (decoupled from visuals/comments)."""
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ValueError(f"speed must be numeric, got {speed!r}")
    speed_f = float(speed)
    if not math.isfinite(speed_f) or speed_f <= 0.0 or speed_f > 4.0:
        raise ValueError(f"speed must be finite and in (0.0, 4.0], got {speed!r}")
    payload = {
        "chapter_id": chapter_id,
        "voice_id": voice_id,
        "speed": round(speed_f, 4),
        "beats": [
            {
                "beat_id": b.beat_id,
                "spoken": b.spoken,
                "pron_overrides": [
                    {
                        "target": ov.target,
                        "syllables": list(ov.syllables),
                        "source": ov.source,
                        "homophone_fallback": ov.homophone_fallback,
                    }
                    for ov in b.pron_overrides
                ],
            }
            for b in beats
        ],
    }
    return canonical_json_hash(payload)


def _request_llm_beat_repair(
    llm_client: OpenAICompatClient,
    *,
    chapter_id: str,
    beat_id: str,
    current_text: str,
    reason: str,
    min_chars: int,
    max_chars: int,
) -> str:
    """Ask LLM to repair ONLY one Beat while preserving meaning, `{{say:...}}`, and `{{pron:...}}`."""
    system_prompt = (
        "你是泛科普视频脚本局部修复器。只输出修复后的单条 Beat 纯中文口播文本，不要输出标题、"
        "Markdown 代码块、解释或注释。必须保留原有的 `{{say:...}}` 和 `{{pron:...}}` 标记，"
        "严禁输出任何 TTS 音素标签（如 `<|phoneme_start|>`）。"
    )
    user_prompt = (
        f"需要修复 ({chapter_id}, {beat_id})。\n"
        f"失败原因：{reason}\n"
        f"目标字数范围：{min_chars}–{max_chars} 字（按口播展开后计）。\n"
        f"当前文本：\n{current_text}\n\n"
        "请在保持原意和事实准确的前提下自然扩写或调整该条 Beat，只返回修复后的文本本身。"
    )
    resp = llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        operation=f"s2_auto_repair_{chapter_id}_{beat_id}",
        category="llm_auto_repair",
        temperature=0.3,
        max_tokens=512,
    )
    repaired = resp.content.strip()
    if repaired.startswith("```"):
        lines = [ln for ln in repaired.splitlines() if not ln.strip().startswith("```")]
        repaired = "\n".join(lines).strip()
    return repaired


def _extract_normalized_inline_tags(text: str) -> Counter[Tuple[str, ...]]:
    """Extract multiset of normalized `(kind, surface, value[, fallback])` for `{{say:...}}`/`{{pron:...}}`."""
    counts: Counter[Tuple[str, ...]] = Counter()
    for raw_tag in _INLINE_OVERRIDE_TAG_RE.findall(text):
        inner = raw_tag[2:-2]
        kind, rest = inner.split(":", 1)
        kind_l = kind.strip().lower()
        parts = [re.sub(r"\s+", " ", unicodedata.normalize("NFKC", part).strip()) for part in rest.split("|")]
        if kind_l == "pron" and len(parts) >= 2:
            parts[1] = parts[1].lower().replace("ü", "v").replace("u:", "v")
        counts[(kind_l, *parts)] += 1
    return counts


def _validate_no_provider_tags(beat: CompiledBeatScript) -> None:
    for field_name, val in (("display", beat.display), ("spoken", beat.spoken)):
        if _FORBIDDEN_PROVIDER_TAG_RE.search(val):
            raise ScriptCompileError(
                f"Provider-specific TTS tag detected in ({beat.chapter_id}, {beat.beat_id}).{field_name}; "
                "Stage 2 compiled JSON must remain strictly provider-agnostic.",
                chapter_id=beat.chapter_id,
                beat_id=beat.beat_id,
                field=field_name,
            )


def _serialize_compiled_beat(
    compiled: CompiledBeatScript,
    *,
    est_dur_ms: int,
    allow_fast: bool,
) -> Dict[str, Any]:
    def _ov_dict(ov: PronOverride) -> Dict[str, Any]:
        return {
            "target": ov.target,
            "syllables": list(ov.syllables),
            "source": ov.source,
            "homophone_fallback": ov.homophone_fallback,
        }

    return {
        "chapter_id": compiled.chapter_id,
        "beat_id": compiled.beat_id,
        "raw_text": compiled.raw_text,
        "display": compiled.display,
        "spoken": compiled.spoken,
        "est_dur_ms": est_dur_ms,
        "allow_fast": allow_fast,
        "spans": [
            {
                "span_id": sp.span_id,
                "beat_id": sp.beat_id,
                "display_text": sp.display_text,
                "spoken_text": sp.spoken_text,
                "rule": sp.rule,
                "display_start": sp.display_start,
                "display_end": sp.display_end,
                "spoken_start": sp.spoken_start,
                "spoken_end": sp.spoken_end,
                "pron_override": _ov_dict(sp.pron_override) if sp.pron_override else None,
            }
            for sp in compiled.spans
        ],
        "pron_overrides": [_ov_dict(ov) for ov in compiled.pron_overrides],
        "tn_changes": [
            {
                "beat_id": ch.beat_id,
                "original": ch.original,
                "expanded": ch.expanded,
                "rule": ch.rule,
            }
            for ch in compiled.tn_changes
        ],
    }


def compile_script_markdown(
    md_text: str,
    *,
    job_id: str,
    style_profile_dir: Optional[Path | str] = None,
    cli_style_overrides: Optional[Dict[str, Any]] = None,
    lexicon_path: Optional[Path | str] = None,
    allow_fast_beat: bool = False,
    voice_id: str = "default",
    speed: float = 1.0,
    auto_repair: bool = False,
    llm_client: Optional[OpenAICompatClient] = None,
    max_repair_retries: int = MAX_AUTO_REPAIR_RETRIES,
    source_path: Optional[Path | str] = None,
    save_backup: bool = False,
) -> Tuple[ScriptCompileResult, str]:
    """Compile `02_script.md` string (with transactional comment-preserving Auto-Repair write-back).

    Returns `(ScriptCompileResult, final_md_text)`.
    """
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string.")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise ValueError(f"speed must be numeric, got {speed!r}")
    if not math.isfinite(float(speed)) or float(speed) <= 0.0 or float(speed) > 4.0:
        raise ValueError(f"speed must be finite and in (0.0, 4.0], got {speed!r}")
    if isinstance(max_repair_retries, bool) or not isinstance(max_repair_retries, int) or max_repair_retries < 0:
        raise ValueError(f"max_repair_retries must be a non-negative integer, got {max_repair_retries!r}")

    style_cfg = resolve_script_style_config(
        profile_dir=style_profile_dir,
        cli_overrides=cli_style_overrides,
    )
    lexicon = load_polyphone_lexicon(lexicon_path)

    # Default hard gate is strictly MIN_VISUAL_CHANGE_S (3.5s / 3500ms, ~17 chars @ 4.8 chars/s).
    # Only raise above 3.5s when explicitly overridden via CLI or --style-profile (resolved once in style_cfg).
    gate_min_s = (
        style_cfg.effective_visual_change_s
        if style_cfg.has_explicit_visual_change_s
        else MIN_VISUAL_CHANGE_S
    )
    speed_f = float(speed)
    effective_cps = style_cfg.target_chars_per_sec * speed_f
    min_beat_dur_ms = round(gate_min_s * 1000)
    min_chars = math.ceil(gate_min_s * effective_cps)

    current_md = md_text
    repaired_beats: List[str] = []
    warnings: List[str] = list(style_cfg.warnings)

    chapters = parse_script_markdown(current_md)
    compiled_chapters_json: List[Dict[str, Any]] = []
    all_compiled_beats: List[CompiledBeatScript] = []

    for ch in chapters:
        ch_compiled_beats: List[CompiledBeatScript] = []
        ch_beats_json: List[Dict[str, Any]] = []
        ch_total_dur_ms = 0

        for beat in ch.beats:
            effective_allow_fast = bool(allow_fast_beat or beat.allow_fast)
            beat_text = beat.raw_text
            required_inline_tags = _extract_normalized_inline_tags(beat.raw_text)
            attempts = 0
            while True:
                try:
                    compiled = compile_beat_text(
                        beat_text,
                        chapter_id=ch.chapter_id,
                        beat_id=beat.beat_id,
                        lexicon=lexicon,
                    )
                    _validate_no_provider_tags(compiled)
                    est_dur_ms = estimate_beat_duration_ms(
                        compiled.spoken,
                        chars_per_sec=style_cfg.target_chars_per_sec,
                        speed=speed_f,
                    )
                    if est_dur_ms <= 0:
                        raise ScriptCompileError(
                            f"Beat ({ch.chapter_id}, {beat.beat_id}) has zero spoken content.",
                            chapter_id=ch.chapter_id,
                            beat_id=beat.beat_id,
                            field="text",
                            line_no=beat.heading_line_no,
                        )
                    if est_dur_ms < min_beat_dur_ms and not effective_allow_fast:
                        raise ScriptCompileError(
                            f"BEAT_TOO_SHORT ({ch.chapter_id}, {beat.beat_id}): "
                            f"est_dur_ms={est_dur_ms}ms < min={min_beat_dur_ms}ms "
                            f"(at {effective_cps:.4g} chars/s [base={style_cfg.target_chars_per_sec}, speed={speed_f}x], need >= {min_chars} spoken chars). "
                            "Expand beat, pass --allow-fast-beat, add `<!-- allow_fast: true -->`, "
                            "or enable --auto-repair.",
                            chapter_id=ch.chapter_id,
                            beat_id=beat.beat_id,
                            field="est_dur_ms",
                            line_no=beat.heading_line_no,
                        )
                    spoken_units = count_spoken_chars(compiled.spoken)
                    if spoken_units > style_cfg.max_beat_chars:
                        warnings.append(
                            f"BEAT_OVER_MAX_CHARS ({ch.chapter_id}/{beat.beat_id}): "
                            f"{spoken_units} > max_beat_chars={style_cfg.max_beat_chars}"
                        )
                    break
                except (ScriptCompileError, ValueError) as exc:
                    can_repair = (
                        auto_repair
                        and llm_client is not None
                        and attempts < max_repair_retries
                        and (not isinstance(exc, ScriptCompileError) or exc.field in ("est_dur_ms", "text", None))
                    )
                    if not can_repair:
                        if isinstance(exc, ScriptCompileError):
                            raise
                        raise ScriptCompileError(
                            f"Compilation failed at ({ch.chapter_id}, {beat.beat_id}): {exc}",
                            chapter_id=ch.chapter_id,
                            beat_id=beat.beat_id,
                            line_no=beat.heading_line_no,
                        ) from exc

                    last_reason = str(exc)
                    while attempts < max_repair_retries:
                        attempts += 1
                        new_body = _request_llm_beat_repair(
                            llm_client,
                            chapter_id=ch.chapter_id,
                            beat_id=beat.beat_id,
                            current_text=beat_text,
                            reason=last_reason,
                            min_chars=min_chars,
                            max_chars=style_cfg.max_beat_chars,
                        )
                        try:
                            # Enforce preservation of all original {{say:...}} / {{pron:...}} tags (whitespace/NFKC normalized)
                            if required_inline_tags:
                                repaired_tags = _extract_normalized_inline_tags(new_body)
                                missing_counter = required_inline_tags - repaired_tags
                                if missing_counter:
                                    missing_tags = [
                                        f"{{{{{t[0]}:{'|'.join(t[1:])}}}}}"
                                        for t in missing_counter.elements()
                                    ]
                                    raise ValueError(
                                        f"Auto-repair dropped required inline tag(s): {missing_tags}"
                                    )
                            # Patch in-memory only; transactional write-back happens only after full pass.
                            current_md = patch_beat_in_markdown(
                                current_md,
                                chapter_id=ch.chapter_id,
                                beat_id=beat.beat_id,
                                new_body_text=new_body,
                            )
                        except ValueError as patch_exc:
                            last_reason = str(patch_exc)
                            if attempts >= max_repair_retries:
                                raise ScriptCompileError(
                                    f"Auto-repair failed validation at ({ch.chapter_id}, {beat.beat_id}): {patch_exc}",
                                    chapter_id=ch.chapter_id,
                                    beat_id=beat.beat_id,
                                    field="text",
                                    line_no=beat.heading_line_no,
                                ) from patch_exc
                            continue
                        # Re-extract normalized text identically to parse_script_markdown
                        beat_text, _ = _extract_beat_text_and_flags("", new_body.splitlines())
                        key = f"{ch.chapter_id}/{beat.beat_id}"
                        if key not in repaired_beats:
                            repaired_beats.append(key)
                        break

            ch_compiled_beats.append(compiled)
            all_compiled_beats.append(compiled)
            ch_total_dur_ms += est_dur_ms
            ch_beats_json.append(
                _serialize_compiled_beat(
                    compiled,
                    est_dur_ms=est_dur_ms,
                    allow_fast=effective_allow_fast,
                )
            )

        audio_hash = compute_chapter_audio_hash(
            chapter_id=ch.chapter_id,
            beats=ch_compiled_beats,
            voice_id=voice_id,
            speed=speed,
        )
        compiled_chapters_json.append(
            {
                "chapter_id": ch.chapter_id,
                "title": ch.title,
                "audio_hash": audio_hash,
                "est_total_dur_ms": ch_total_dur_ms,
                "beats": ch_beats_json,
            }
        )

    source_sha256 = sha256_bytes(current_md.encode("utf-8"))
    review_polyphones = detect_review_polyphones(all_compiled_beats)
    artifact_dict: Dict[str, Any] = {
        "schema_version": "1.0",
        "job_id": job_id.strip(),
        "source_sha256": source_sha256,
        "chars_per_sec": style_cfg.target_chars_per_sec,
        "chapters": compiled_chapters_json,
        "review_polyphones": review_polyphones,
    }

    # Validate against Pydantic v2 contract when Pydantic is installed
    try:
        from backend.schemas.script import ScriptCompiledArtifact

        validated = ScriptCompiledArtifact.model_validate(artifact_dict)
        artifact_dict = validated.model_dump(mode="json")
    except ImportError:
        pass

    # Transactional write-back: ONLY commit backup & repaired 02_script.md after full pass
    if source_path is not None and repaired_beats and current_md != md_text:
        src_p = Path(source_path)
        if save_backup:
            atomic_write_text(src_p.with_suffix(src_p.suffix + ".bak"), md_text)
        atomic_write_text(src_p, current_md)

    tn_summary = format_tn_summary(all_compiled_beats)
    return (
        ScriptCompileResult(
            artifact=artifact_dict,
            tn_summary=tn_summary,
            style_config=style_cfg,
            repaired_beats=repaired_beats,
            warnings=warnings,
        ),
        current_md,
    )


def compile_script_file(
    script_md_path: Path | str,
    *,
    output_path: Optional[Path | str] = None,
    job_id: Optional[str] = None,
    style_profile_dir: Optional[Path | str] = None,
    cli_style_overrides: Optional[Dict[str, Any]] = None,
    lexicon_path: Optional[Path | str] = None,
    allow_fast_beat: bool = False,
    voice_id: str = "default",
    speed: float = 1.0,
    auto_repair: bool = False,
    llm_client: Optional[OpenAICompatClient] = None,
    max_repair_retries: int = MAX_AUTO_REPAIR_RETRIES,
    save_backup: bool = False,
) -> ScriptCompileResult:
    """Read `02_script.md`, compile (with optional Auto-Repair write-back), and atomically write JSON."""
    src = Path(script_md_path)
    if not src.exists():
        raise FileNotFoundError(f"Script markdown file not found: {src}")
    resolved_job_id = job_id if job_id is not None else (src.parent.name or "default_job")
    out = Path(output_path) if output_path is not None else src.with_name("02_script_compiled.json")

    md_text = src.read_text(encoding="utf-8")
    result, _final_md = compile_script_markdown(
        md_text,
        job_id=resolved_job_id,
        style_profile_dir=style_profile_dir,
        cli_style_overrides=cli_style_overrides,
        lexicon_path=lexicon_path,
        allow_fast_beat=allow_fast_beat,
        voice_id=voice_id,
        speed=speed,
        auto_repair=auto_repair,
        llm_client=llm_client,
        max_repair_retries=max_repair_retries,
        source_path=src,
        save_backup=save_backup,
    )
    atomic_write_json(out, result.artifact)
    result.output_path = out
    return result


def generate_script_draft(
    source_text: str,
    *,
    llm_client: OpenAICompatClient,
    topic_title: str = "",
    style_profile_dir: Optional[Path | str] = None,
    cli_style_overrides: Optional[Dict[str, Any]] = None,
    target_chapters: int = 3,
) -> str:
    """Generate an initial human-editable `02_script.md` draft from source notes via LLM."""
    if not source_text.strip():
        raise ValueError("source_text must not be empty.")
    style_cfg = resolve_script_style_config(
        profile_dir=style_profile_dir,
        cli_overrides=cli_style_overrides,
    )
    min_chars = math.ceil(style_cfg.effective_visual_change_s * style_cfg.target_chars_per_sec)
    hook_hint = f"开篇风格要求：{style_cfg.hook_style}。" if style_cfg.hook_style else ""
    system_prompt = (
        "你是泛科普视频编剧。请严格按以下 Markdown 格式输出 `02_script.md`：\n"
        "- 每章用 `## Chapter [ch01] 章节标题`（编号 ch01, ch02...）\n"
        "- 每条分句用 `### Beat [b01]`（章内编号 b01, b02...）\n"
        f"- 每条 Beat 至少 {min_chars} 个汉字、不超过 {style_cfg.max_beat_chars} 字\n"
        "- 歧义数字或专名可用 `{{say:原词|口播}}` 或 `{{pron:词|pin1 yin1}}` 标注\n"
        "- 严禁输出任何 TTS 厂商音素标签。只输出 Markdown 正文。"
    )
    user_prompt = (
        f"主题：{topic_title or '科普解读'}\n"
        f"目标章节数：约 {max(1, int(target_chapters))} 章。{hook_hint}\n"
        f"参考素材：\n{source_text.strip()}\n"
    )
    resp = llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        operation="s2_generate_script_draft",
        category="llm",
        temperature=0.4,
        max_tokens=3072,
    )
    draft = resp.content.strip()
    if draft.startswith("```"):
        lines = [ln for ln in draft.splitlines() if not ln.strip().startswith("```")]
        draft = "\n".join(lines).strip()
    return draft + "\n"


def add_compile_script_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "compile-script",
        help="Compile Stage 2 `02_script.md` -> `02_script_compiled.json` with deterministic TN & gates",
    )
    p.add_argument("script_md", type=str, help="Path to 02_script.md")
    p.add_argument("-o", "--output", type=str, default=None, help="Output JSON path (default: 02_script_compiled.json)")
    p.add_argument("--job-id", type=str, default=None, help="Explicit job_id (default: parent dir name)")
    p.add_argument("--style-profile", type=str, default=None, help="Optional --style-profile directory")
    p.add_argument("--chars-per-sec", type=float, default=None, help="Override calibrated speaking rate (default: 4.8)")
    p.add_argument("--min-visual-change-s", type=float, default=None, help="Override visual change interval (clamped >= 3.5s)")
    p.add_argument("--lexicon", type=str, default=None, help="Optional custom polyphones.yaml path")
    p.add_argument("--voice-id", type=str, default="default", help="Voice ID included in chapter audio_hash")
    p.add_argument("--speed", type=float, default=1.0, help="Speech speed factor included in chapter audio_hash")
    p.add_argument("--allow-fast-beat", action="store_true", help="Allow beats shorter than 3.5s")
    p.add_argument("--auto-repair", action="store_true", help="Auto-repair short/failing beats via LLM with atomic write-back")
    p.add_argument(
        "--max-repair-retries",
        type=int,
        default=MAX_AUTO_REPAIR_RETRIES,
        help=f"Max LLM auto-repair retries per beat (default: {MAX_AUTO_REPAIR_RETRIES})",
    )
    p.add_argument("--no-backup", action="store_true", help="Skip creating .bak backup when --auto-repair modifies 02_script.md")
    p.add_argument("--max-cost-usd", type=float, default=None, help="Hard USD budget circuit breaker for --auto-repair LLM calls")
    p.add_argument("--json", action="store_true", help="Print compiled artifact summary as JSON")
    p.set_defaults(func=_cmd_compile_script)


def _cmd_compile_script(args: argparse.Namespace) -> int:
    cli_overrides: Dict[str, Any] = {}
    if args.chars_per_sec is not None:
        cli_overrides["target_chars_per_sec"] = args.chars_per_sec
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
        res = compile_script_file(
            args.script_md,
            output_path=args.output,
            job_id=args.job_id,
            style_profile_dir=args.style_profile,
            cli_style_overrides=cli_overrides,
            lexicon_path=args.lexicon,
            allow_fast_beat=args.allow_fast_beat,
            voice_id=args.voice_id,
            speed=args.speed,
            auto_repair=args.auto_repair,
            llm_client=llm_client,
            max_repair_retries=args.max_repair_retries,
            save_backup=not args.no_backup,
        )
    except (ScriptCompileError, FileNotFoundError, ValueError, RuntimeError) as exc:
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
                            "chapter_id": c["chapter_id"],
                            "audio_hash": c["audio_hash"],
                            "beat_count": len(c["beats"]),
                            "est_total_dur_ms": c["est_total_dur_ms"],
                        }
                        for c in res.artifact["chapters"]
                    ],
                    "review_polyphones": res.artifact["review_polyphones"],
                    "repaired_beats": res.repaired_beats,
                    "warnings": res.warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Compiled {args.script_md} -> {res.output_path}")
        print(f"source_sha256: {res.artifact['source_sha256']}")
        print("\n=== TN 展开对照摘要 ===")
        print(res.tn_summary)
        if res.artifact["review_polyphones"]:
            print("\n=== REVIEW 多音字提示 ===")
            print(", ".join(res.artifact["review_polyphones"]))
        if res.warnings:
            print("\n=== WARNINGS ===")
            for w in res.warnings:
                print(f"- {w}")
    return 0
