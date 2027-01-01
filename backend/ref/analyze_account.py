"""M2-2 Account Transcript Library Analyzer (`knowflow ref analyze-account <dir>`).

Reads 1-50 local transcripts (`.md`, `.txt`, `.srt`, `.vtt`) from a user-supplied directory,
extracts opening hooks, Beat pacing, data-citation density, and transition markers, and
writes a Stage-2-compatible `writing_style.yaml` ready for `--style-profile <dir>`.

MIT Repository Boundary:
- Processes strictly user-supplied local files; zero platform scraping or cookie handling.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.storage import atomic_write_text
from backend.core.security import build_default_scrubber
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.ref.manifest import (
    TRANSCRIPT_EXTENSIONS,
    RefManifestError,
    _check_path_and_ancestors_not_symlink,
    _resolve_contained_file,
)

MAX_ACCOUNT_TRANSCRIPTS = 50
MAX_TRANSCRIPT_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per transcript file

_SRT_CUE_RE = re.compile(
    r"^\s*\d+:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d+:\d{2}:\d{2}[,.]\d{3}.*$"
)
_VTT_SHORT_CUE_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}[.,]\d{3}.*$"
)
_HTML_TAG_RE = re.compile(
    r"</?[A-Za-z][A-Za-z0-9._-]*(?:\s+[^>]*)?>|<\d{1,2}:\d{2}:\d{2}[.,]\d{3}>|<\d{1,2}:\d{2}[.,]\d{3}>"
)
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n.*?\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;；\n]+")

_QUANT_DATA_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:%|％|万|亿|千|百|倍|年|个月|天|小时|分钟|秒|元|美元|亿元|万元|万人|公里|千米|米|吨|千克|公斤|℃|度|Hz|kHz|MHz|GHz|KB|MB|GB|TB|bps|kbps|Mbps))"
    r"|(?:(?:19|20)\d{2}\s*年)"
)
_SOURCE_CITE_RE = re.compile(
    r"(?:根据|据|数据显示|统计显示|研究表明|论文指出|报告显示|白皮书|国家统计局|央行|美联储|世界银行|IMF|WHO|Nature|Science|Cell|Lancet|《[^》]{1,30}》)"
)

_CONTRARIAN_HOOK_RE = re.compile(
    r"(?:为什么|为何|难道|你以为|很多人以为|其实|真相|误区|颠覆|反常识|骗局|错觉|别再|真的吗|[？?])"
)
_STORY_HOOK_RE = re.compile(
    r"(?:想象一下|有一天|曾经|年前|故事|如果有一天|假设你|回到\d|那一年|试想)"
)

TRANSITION_MARKERS: Tuple[str, ...] = (
    "但是",
    "然而",
    "不过",
    "其实",
    "换句话说",
    "也就是说",
    "更重要的是",
    "问题在于",
    "接下来",
    "首先",
    "其次",
    "最后",
    "所以",
    "因此",
    "不仅如此",
    "与此同时",
    "相比之下",
    "本质上",
    "归根结底",
    "反过来",
)

_SAFE_PROFILE_NAME_RE = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")


class RefAnalysisError(RuntimeError):
    """Structured error for M2-2 account/video reference analysis."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_single_line(text: str, *, max_len: int = 160) -> str:
    cleaned = "".join(
        " " if (ord(c) < 32 or ord(c) == 127 or c in ("\u2028", "\u2029", "\x85")) else c
        for c in text
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def _effective_char_count(text: str) -> int:
    """Count non-whitespace characters for CJK-friendly length and density metrics."""
    return sum(1 for ch in text if not ch.isspace())


def parse_transcript_text(raw_text: str, *, suffix: str) -> str:
    """Normalize `.md`, `.txt`, `.srt`, or `.vtt` transcript content into clean prose paragraphs."""
    ext = suffix.lower()
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if ext in (".srt", ".vtt"):
        lines_out: List[str] = []
        blocks = re.split(r"\r?\n\s*\r?\n", text)
        for block in blocks:
            raw_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not raw_lines:
                continue
            first_up = raw_lines[0].upper()
            if ext == ".vtt" and (
                first_up.startswith("WEBVTT")
                or first_up.startswith("NOTE")
                or first_up.startswith("STYLE")
                or first_up.startswith("REGION")
            ):
                continue
            cue_idx: Optional[int] = None
            for i, ln in enumerate(raw_lines):
                if _SRT_CUE_RE.match(ln) or _VTT_SHORT_CUE_RE.match(ln):
                    cue_idx = i
                    break
            if cue_idx is not None:
                body_lines = raw_lines[cue_idx + 1 :]
            else:
                # Skip standalone VTT header blocks (e.g., Kind: captions / Language: zh)
                if ext == ".vtt" and all(re.match(r"^[A-Za-z][A-Za-z0-9_-]*\s*:", ln) for ln in raw_lines):
                    continue
                body_lines = raw_lines
            for ln in body_lines:
                cleaned = _HTML_TAG_RE.sub("", ln).strip()
                if cleaned:
                    lines_out.append(cleaned)
        return "\n".join(lines_out)

    # Markdown / plain text
    text = _FRONTMATTER_RE.sub("", text, count=1)
    text = _CODE_FENCE_RE.sub("", text)
    text = _MD_HEADING_RE.sub("", text)
    paragraphs: List[str] = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        cleaned_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if cleaned_lines:
            paragraphs.append(" ".join(cleaned_lines))
    return "\n\n".join(paragraphs)


def classify_opening_hook(text: str) -> Tuple[str, str]:
    """Classify the opening hook style from the first ~120 chars of a transcript."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    hook_excerpt = _sanitize_single_line(
        "；".join(sentences[:2]) if len(sentences) >= 2 and len(sentences[0]) < 24 else (sentences[0] if sentences else text),
        max_len=120,
    )
    probe = hook_excerpt[:120]
    has_question = bool(_CONTRARIAN_HOOK_RE.search(probe))
    has_data = bool(_QUANT_DATA_RE.search(probe))
    has_story = bool(_STORY_HOOK_RE.search(probe))
    if has_question:
        return "contrarian_question", hook_excerpt
    if has_data:
        return "data_shock", hook_excerpt
    if has_story:
        return "story_suspense", hook_excerpt
    return "direct_conclusion", hook_excerpt


def count_data_citations(text: str) -> int:
    """Count quantitative data points and explicit source-citation markers."""
    return len(_QUANT_DATA_RE.findall(text)) + len(_SOURCE_CITE_RE.findall(text))


def extract_transition_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for marker in TRANSITION_MARKERS:
        n = text.count(marker)
        if n > 0:
            counts[marker] += n
    return counts


def _discover_transcript_files(source_dir: Path) -> List[Tuple[str, Path]]:
    """Deterministically discover transcript files inside `source_dir`, rejecting symlinks."""
    found: List[Tuple[str, Path]] = []

    def _walk(cur_dir: Path, rel_prefix: str) -> None:
        try:
            entries = sorted(os.scandir(cur_dir), key=lambda e: e.name)
        except OSError as exc:
            raise RefAnalysisError("REF_SCAN_IO_ERROR", f"Cannot read directory {cur_dir}: {exc}") from exc
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            entry_path = cur_dir / name
            if entry.is_symlink():
                raise RefAnalysisError(
                    "REF_SYMLINK_FORBIDDEN",
                    f"Symlink is forbidden inside transcript directory: {rel}",
                )
            if entry.is_dir(follow_symlinks=False):
                _walk(entry_path, rel)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            if entry_path.suffix.lower() in TRANSCRIPT_EXTENSIONS:
                found.append((rel, entry_path))

    _walk(source_dir, "")
    return found


def _ensure_finite_numbers(obj: Any, *, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RefAnalysisError("REF_NON_FINITE_NUMBER", f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _ensure_finite_numbers(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _ensure_finite_numbers(v, path=f"{path}[{i}]")


def _dump_writing_style_yaml(data: Dict[str, Any]) -> str:
    """Serialize `writing_style.yaml` cleanly (PyYAML when available, else deterministic YAML).

    Guarantees all Stage-2 `StyleProfileConfig` scalar keys appear at top-level so both
    PyYAML and Stage 2's stdlib flat-YAML fallback parse them identically.
    """
    _ensure_finite_numbers(data)
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(
            data,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
        )
    except ImportError:
        def _yaml_scalar(obj: Any) -> str:
            return (
                json.dumps(obj, ensure_ascii=False)
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
                .replace("\x85", "\\u0085")
            )

        lines: List[str] = []
        for k, v in data.items():
            if v is None:
                continue
            if isinstance(v, bool):
                lines.append(f"{k}: {'true' if v else 'false'}")
            elif isinstance(v, (int, float)):
                lines.append(f"{k}: {v}")
            elif isinstance(v, str):
                lines.append(f"{k}: {_yaml_scalar(v)}")
            elif isinstance(v, list):
                lines.append(f"{k}:")
                for item in v:
                    lines.append(f"  - {_yaml_scalar(item)}")
            elif isinstance(v, dict):
                lines.append(f"{k}:")
                for dk, dv in v.items():
                    lines.append(f"  {dk}: {_yaml_scalar(dv)}")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class AccountAnalysisResult:
    """Structured output returned by `analyze_account_transcripts`."""

    output_path: Path
    profile_name: str
    transcript_count: int
    skipped_count: int
    writing_style: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)
    cost_usd: float = 0.0


def analyze_account_transcripts(
    source_dir: Path | str,
    *,
    output_path: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    profile_name: Optional[str] = None,
    max_transcripts: int = MAX_ACCOUNT_TRANSCRIPTS,
    llm_client: Optional[Any] = None,
    cost_guard: Optional[CostGuard] = None,
    telemetry: Optional[TelemetryRecorder] = None,
    lock_timeout: float = 10.0,
) -> AccountAnalysisResult:
    """Analyze 1-50 local transcripts and write Stage-2-compatible `writing_style.yaml`."""
    if isinstance(max_transcripts, bool) or not isinstance(max_transcripts, int) or not (1 <= max_transcripts <= MAX_ACCOUNT_TRANSCRIPTS):
        raise RefAnalysisError(
            "REF_INVALID_ARGUMENT",
            f"max_transcripts must be an integer in [1, {MAX_ACCOUNT_TRANSCRIPTS}], got {max_transcripts!r}.",
        )

    root = Path(source_dir)
    try:
        _check_path_and_ancestors_not_symlink(root, label="source_dir")
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    if not root.exists() or not root.is_dir():
        raise RefAnalysisError("REF_SOURCE_DIR_MISSING", f"Transcript directory does not exist: {root}")

    if output_path is not None and output_dir is not None:
        raise RefAnalysisError(
            "REF_INVALID_ARGUMENT",
            "Specify either output_path or output_dir, not both.",
        )
    if output_path is not None:
        out_file = Path(output_path)
    elif output_dir is not None:
        out_file = Path(output_dir) / "writing_style.yaml"
    else:
        out_file = root / "style_profile" / "writing_style.yaml"

    try:
        _check_path_and_ancestors_not_symlink(out_file, label="writing_style.yaml")
        if out_file.exists() and out_file.is_dir():
            raise RefAnalysisError(
                "REF_INVALID_OUTPUT_PATH",
                f"output_path must be a file path, not an existing directory: {out_file}",
            )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        _check_path_and_ancestors_not_symlink(out_file, label="writing_style.yaml")
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    except OSError as exc:
        raise RefAnalysisError("REF_OUTPUT_IO_ERROR", f"Cannot prepare output directory {out_file.parent}: {exc}") from exc

    discovered = _discover_transcript_files(root)
    if not discovered:
        raise RefAnalysisError(
            "REF_NO_TRANSCRIPTS",
            f"No supported transcript files ({', '.join(sorted(TRANSCRIPT_EXTENSIONS))}) found in {root}.",
        )

    warnings: List[str] = []
    if len(discovered) > max_transcripts:
        warnings.append(
            f"REF_TRANSCRIPT_CAP_APPLIED: found {len(discovered)} transcripts; analyzed first {max_transcripts} (sorted deterministically)."
        )
        discovered = discovered[:max_transcripts]

    char_counts: List[int] = []
    sentence_lengths: List[int] = []
    paragraph_lengths: List[int] = []
    hook_counter: Counter[str] = Counter()
    hook_samples: List[str] = []
    transition_counter: Counter[str] = Counter()
    total_citations = 0
    total_chars = 0
    analyzed_files: List[str] = []
    skipped_count = 0
    llm_excerpts: List[str] = []

    for rel, fpath in discovered:
        try:
            _resolve_contained_file(root, rel, label="transcript")
        except RefManifestError as exc:
            raise RefAnalysisError(exc.code, exc.message) from exc

        try:
            size_bytes = fpath.stat().st_size
        except OSError as exc:
            warnings.append(f"REF_TRANSCRIPT_UNREADABLE: {rel}: {exc}")
            skipped_count += 1
            continue

        if size_bytes <= 0:
            warnings.append(f"REF_TRANSCRIPT_EMPTY: {rel} is empty; skipped.")
            skipped_count += 1
            continue
        if size_bytes > MAX_TRANSCRIPT_FILE_BYTES:
            warnings.append(
                f"REF_TRANSCRIPT_TOO_LARGE: {rel} ({size_bytes} bytes) exceeds {MAX_TRANSCRIPT_FILE_BYTES} bytes; skipped."
            )
            skipped_count += 1
            continue

        try:
            raw = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw = fpath.read_text(encoding="utf-8-sig", errors="replace")
            except OSError as exc:
                warnings.append(f"REF_TRANSCRIPT_UNREADABLE: {rel}: {exc}")
                skipped_count += 1
                continue
        except OSError as exc:
            warnings.append(f"REF_TRANSCRIPT_UNREADABLE: {rel}: {exc}")
            skipped_count += 1
            continue

        clean = parse_transcript_text(raw, suffix=fpath.suffix)
        c_len = _effective_char_count(clean)
        if c_len == 0:
            warnings.append(f"REF_TRANSCRIPT_EMPTY: {rel} has no text after parsing; skipped.")
            skipped_count += 1
            continue

        analyzed_files.append(rel)
        char_counts.append(c_len)
        total_chars += c_len

        sents = [_effective_char_count(s) for s in _SENTENCE_SPLIT_RE.split(clean) if _effective_char_count(s) > 0]
        sentence_lengths.extend(sents)
        paras = [_effective_char_count(p) for p in clean.split("\n\n") if _effective_char_count(p) > 0]
        paragraph_lengths.extend(paras)

        hook_type, hook_sample = classify_opening_hook(clean)
        hook_counter[hook_type] += 1
        if len(hook_samples) < 5 and hook_sample:
            hook_samples.append(hook_sample)

        total_citations += count_data_citations(clean)
        transition_counter.update(extract_transition_counts(clean))

        if len(llm_excerpts) < 8:
            llm_excerpts.append(f"[{rel}] {_sanitize_single_line(clean, max_len=400)}")

    if not analyzed_files:
        raise RefAnalysisError(
            "REF_NO_VALID_TRANSCRIPTS",
            f"All {len(discovered)} discovered transcript files were empty, oversized, or unreadable.",
        )

    avg_chars = round(sum(char_counts) / len(char_counts), 1)
    avg_sent = round(sum(sentence_lengths) / max(1, len(sentence_lengths)), 1)
    med_sent = round(float(statistics.median(sentence_lengths)) if sentence_lengths else avg_sent, 1)
    avg_para = round(sum(paragraph_lengths) / max(1, len(paragraph_lengths)), 1)

    citation_density = round((total_citations * 1000.0) / max(1, total_chars), 2)
    if citation_density >= 8.0:
        data_density_tier = "high"
    elif citation_density >= 3.0:
        data_density_tier = "medium"
    else:
        data_density_tier = "low"

    # Deterministic tie-breaking: sort by (-count, hook_name)
    dominant_hook = sorted(hook_counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    question_hook_ratio = round(hook_counter.get("contrarian_question", 0) / len(analyzed_files), 3)

    # Calibrate Stage-2 compatible StyleProfileConfig parameters within strict schema bounds
    # StyleProfileConfig bounds: max_beat_chars in [17, 300], target_chars_per_sec in (1.0, 10.0]
    max_beat_chars = max(48, min(160, int(round(avg_sent * 2.5))))
    if avg_sent <= 18.0:
        target_cps = 5.2
    elif avg_sent <= 28.0:
        target_cps = 4.8
    else:
        target_cps = 4.4
    if citation_density >= 10.0:
        target_cps = round(max(4.0, target_cps - 0.2), 2)

    top_transitions = [
        {"marker": marker, "count": cnt}
        for marker, cnt in sorted(transition_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    transition_density = round((sum(transition_counter.values()) * 1000.0) / max(1, total_chars), 2)

    raw_prof = (profile_name or root.name or "account_style").strip()
    safe_prof = _SAFE_PROFILE_NAME_RE.sub("_", raw_prof).strip("._-")[:64].strip("._-") or "account_style"

    llm_notes: Optional[Dict[str, Any]] = None
    cost_usd = 0.0
    if llm_client is not None:
        prompt_body = "\n".join(llm_excerpts)[:4000]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a popular-science script style analyst. Return strict JSON with keys: "
                    "hook_style (one of contrarian_question, data_shock, story_suspense, direct_conclusion), "
                    "tone_summary (short string <= 120 chars), rhetorical_patterns (list of up to 4 short strings)."
                ),
            },
            {
                "role": "user",
                "content": f"Analyze these {len(analyzed_files)} transcript excerpts:\n{prompt_body}",
            },
        ]
        try:
            resp = llm_client.chat_json(
                messages,
                operation="ref_analyze_account",
                cost_guard=cost_guard,
                telemetry=telemetry,
            )
            parsed_llm = resp.parsed_json if hasattr(resp, "parsed_json") else resp
            raw_cost = getattr(resp, "cost_usd", 0.0)
            if raw_cost is None:
                cost_usd = 0.0
            else:
                if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
                    raise ValueError(f"LLM response cost_usd must be numeric, got {raw_cost!r}")
                cost_usd = float(raw_cost)
                if not math.isfinite(cost_usd) or cost_usd < 0.0:
                    raise ValueError(f"LLM response cost_usd must be finite and >= 0, got {cost_usd!r}")
            if isinstance(parsed_llm, dict):
                cand_hook = parsed_llm.get("hook_style")
                if cand_hook in ("contrarian_question", "data_shock", "story_suspense", "direct_conclusion"):
                    dominant_hook = cand_hook
                tone = parsed_llm.get("tone_summary")
                patterns = parsed_llm.get("rhetorical_patterns")
                llm_notes = {
                    "tone_summary": _sanitize_single_line(str(tone), max_len=140) if isinstance(tone, str) and tone.strip() else "",
                    "rhetorical_patterns": [
                        _sanitize_single_line(str(x), max_len=80)
                        for x in (patterns if isinstance(patterns, list) else [])[:4]
                        if isinstance(x, str) and x.strip()
                    ],
                }
        except Exception as exc:
            # Keep CostBudgetExceededError fatal; non-budget LLM errors raise structured RefAnalysisError
            if isinstance(exc, CostBudgetExceededError):
                raise
            scrubbed = build_default_scrubber().scrub_text(str(exc))
            raise RefAnalysisError("REF_LLM_ANALYSIS_FAILED", f"LLM style refinement failed: {scrubbed}") from exc

    # Top-level scalar keys align directly with backend.schemas.common.StyleProfileConfig
    # NOTE: Do NOT include `effective_visual_change_s` (derived field in merge_style_config).
    writing_style: Dict[str, Any] = {
        "schema_version": "1.0",
        "profile_name": safe_prof,
        "hook_style": dominant_hook,
        "target_chars_per_sec": target_cps,
        "max_beat_chars": max_beat_chars,
        "analysis_mode": "deterministic_plus_llm" if llm_notes is not None else "deterministic",
        "generated_at": _utc_now_iso(),
        "source_transcript_count": len(analyzed_files),
        "skipped_transcript_count": skipped_count,
        "avg_char_count": avg_chars,
        "avg_sentence_chars": avg_sent,
        "median_sentence_chars": med_sent,
        "avg_paragraph_chars": avg_para,
        "data_citation_density_per_1000_chars": citation_density,
        "data_density_tier": data_density_tier,
        "question_hook_ratio": question_hook_ratio,
        "transition_density_per_1000_chars": transition_density,
        "hook_distribution": dict(sorted(hook_counter.items())),
        "top_transition_markers": top_transitions,
        "opening_hooks_sample": hook_samples,
    }
    if llm_notes is not None:
        writing_style["llm_refinement"] = llm_notes

    yaml_text = _dump_writing_style_yaml(writing_style)
    lock_path = out_file.parent / ".knowflow_ref.lock"
    try:
        _check_path_and_ancestors_not_symlink(lock_path, label=".knowflow_ref.lock")
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    lock = JobLock(lock_path, timeout=lock_timeout)
    try:
        with lock:
            _check_path_and_ancestors_not_symlink(out_file, label="writing_style.yaml")
            atomic_write_text(out_file, yaml_text)
    except RefManifestError as exc:
        raise RefAnalysisError(exc.code, exc.message) from exc
    except JobLockTimeoutError as exc:
        raise RefAnalysisError("REF_LOCK_TIMEOUT", str(exc)) from exc

    if telemetry is not None:
        telemetry.record_event(
            "ref_analyze_account",
            {
                "profile_name": safe_prof,
                "transcript_count": len(analyzed_files),
                "hook_style": dominant_hook,
                "max_beat_chars": max_beat_chars,
                "target_chars_per_sec": target_cps,
                "cost_usd": cost_usd,
            },
        )

    return AccountAnalysisResult(
        output_path=out_file,
        profile_name=safe_prof,
        transcript_count=len(analyzed_files),
        skipped_count=skipped_count,
        writing_style=writing_style,
        warnings=warnings,
        cost_usd=cost_usd,
    )
