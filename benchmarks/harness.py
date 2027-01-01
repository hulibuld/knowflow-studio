"""Fixed 3-domain public corpus Benchmark Harness (KnowFlow + --style-profile vs Naive Baseline).

Evaluates 3 fixed public-domain / textbook-verified popular-science corpora:
  1. `01_economics_data`     (经济数据)
  2. `02_history_timeline`   (历史时间线)
  3. `03_social_science_lit` (社科文献)

Metrics reported per corpus & aggregated across arms:
  - Engineering metrics: Stage-2/Stage-3 compile pass, short-beat (<3.5s) violations,
    layout diversity, `--style-profile` 3.5s floor clamp, latency, deterministic digest.
  - Numeric / historical fact fidelity %: boundary- and negation-aware ground-truth
    verification across rendered text only + `data_chart` numeric grounding against
    source text (`validate_data_chart_grounding`).
  - 3-gram Containment deduplication %: `compute_3gram_containment` matching Stage-3
    `validate_beat_containment` semantics (`<= 60%` gate, exact `body_items` and
    `proper_nouns`), explicitly exempting valid `evidence_doc.quote_body`.
  - Structured human checklist (1-5 scale across 5 dimensions) with explicit
    `single_rater_limitation` disclosure.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.core.lock import JobLock, JobLockTimeoutError
from backend.core.storage import atomic_write_json, atomic_write_text
from backend.ref.manifest import RefManifestError, _check_path_and_ancestors_not_symlink
from backend.schemas.common import MIN_VISUAL_CHANGE_S
from backend.stages.s2_script_compiler import (
    ScriptCompileError,
    compile_script_markdown,
    estimate_beat_duration_ms,
    parse_script_markdown,
    resolve_script_style_config,
)
from backend.stages.s3_storyboard_compiler import (
    CONTAINMENT_THRESHOLD,
    StoryboardCompileError,
    _parse_storyboard_yaml_rt,
    _to_plain_data,
    compile_storyboard_yaml,
    compute_3gram_containment,
    normalize_for_quote_match,
    validate_data_chart_grounding,
    validate_layout_diversity,
)

BENCHMARK_CORPORA: Tuple[str, ...] = (
    "01_economics_data",
    "02_history_timeline",
    "03_social_science_lit",
)

BENCHMARK_ARMS: Tuple[str, ...] = (
    "knowflow_styled",
    "naive_baseline",
)

MAX_BENCHMARK_FILE_BYTES: int = 5 * 1024 * 1024  # 5 MiB safety cap per file
DEFAULT_BENCHMARKS_DIR: Path = Path(__file__).resolve().parent

_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；,!?;:\n]|(?<![0-9])\.(?![0-9])")
_NEGATION_CUE_RE = re.compile(
    r"(?:并不是|并非|绝非|不是|不再|没有|未曾|并非为|(?<![A-Za-z])(?:not|never|no\s+longer|false|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|couldn't|shouldn't|wouldn't)(?![A-Za-z]))",
    re.IGNORECASE,
)


class BenchmarkError(RuntimeError):
    """Structured benchmark harness error with machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _md_escape_cell(value: Any) -> str:
    """Escape Markdown table cell content so `|`, backticks, and newlines cannot inject rows/columns."""
    text = str(value)
    text = re.sub(r"[\r\n]+", " ", text).strip()
    return text.replace("|", "\\|").replace("`", "'")


def _safe_read_text(path: Path, *, label: str) -> str:
    try:
        _check_path_and_ancestors_not_symlink(path, label=label)
        if not path.is_file():
            raise BenchmarkError("BENCHMARK_FILE_NOT_FOUND", f"Required benchmark file not found: {path}")
        size = path.stat().st_size
        if size > MAX_BENCHMARK_FILE_BYTES:
            raise BenchmarkError(
                "BENCHMARK_FILE_TOO_LARGE",
                f"Benchmark file exceeds {MAX_BENCHMARK_FILE_BYTES} bytes limit: {path.name}",
            )
        return path.read_text(encoding="utf-8")
    except BenchmarkError:
        raise
    except RefManifestError as exc:
        raise BenchmarkError(exc.code, exc.message) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise BenchmarkError("BENCHMARK_IO_ERROR", f"Cannot read {label} ({path}): {exc}") from exc


def _safe_read_json(path: Path, *, label: str) -> Dict[str, Any]:
    raw = _safe_read_text(path, label=label)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BenchmarkError("BENCHMARK_INVALID_JSON", f"Invalid JSON in {label} ({path.name}): {exc}") from exc
    if not isinstance(data, dict):
        raise BenchmarkError("BENCHMARK_INVALID_JSON", f"JSON root must be an object in {label} ({path.name}).")
    return data


def _validate_human_checklist(
    data: Dict[str, Any],
    corpus_ids: Sequence[str],
    *,
    allowed_corpus_ids: Sequence[str] = BENCHMARK_CORPORA,
) -> Dict[str, Any]:
    single_rater = data.get("single_rater_limitation")
    if not isinstance(single_rater, bool):
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json must declare boolean `single_rater_limitation`.",
        )
    rater_count = data.get("rater_count")
    if isinstance(rater_count, bool) or not isinstance(rater_count, int) or rater_count < 1:
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json `rater_count` must be a positive integer.",
        )
    if rater_count == 1 and not single_rater:
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json with `rater_count == 1` must set `single_rater_limitation` to true.",
        )
    dims = data.get("dimensions")
    if not isinstance(dims, list) or not dims or not all(isinstance(d, str) and d.strip() for d in dims):
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json `dimensions` must be a non-empty list of strings.",
        )
    if len(set(dims)) != len(dims):
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json `dimensions` must not contain duplicate entries.",
        )
    note = data.get("methodology_note")
    if not isinstance(note, str) or not note.strip():
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            "human_checklist.json must include a non-empty `methodology_note`.",
        )
    ratings = data.get("ratings")
    if not isinstance(ratings, dict):
        raise BenchmarkError("BENCHMARK_INVALID_CHECKLIST", "human_checklist.json `ratings` must be an object.")

    allowed_corpora_set = set(allowed_corpus_ids) | set(corpus_ids)
    extra_corpora = sorted(set(ratings.keys()) - allowed_corpora_set)
    if extra_corpora:
        raise BenchmarkError(
            "BENCHMARK_INVALID_CHECKLIST",
            f"human_checklist.json `ratings` contains unknown corpus keys: {extra_corpora}",
        )

    expected_arms = set(BENCHMARK_ARMS)
    expected_dims = set(dims)
    validated_ratings: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cid in corpus_ids:
        c_entry = ratings.get(cid)
        if not isinstance(c_entry, dict):
            raise BenchmarkError("BENCHMARK_INVALID_CHECKLIST", f"Missing checklist ratings for corpus {cid!r}.")
        extra_arms = sorted(set(c_entry.keys()) - expected_arms)
        if extra_arms:
            raise BenchmarkError(
                "BENCHMARK_INVALID_CHECKLIST",
                f"Checklist ratings for corpus {cid!r} contain unknown arms: {extra_arms}",
            )
        validated_ratings[cid] = {}
        for arm in BENCHMARK_ARMS:
            a_entry = c_entry.get(arm)
            if not isinstance(a_entry, dict):
                raise BenchmarkError(
                    "BENCHMARK_INVALID_CHECKLIST",
                    f"Missing checklist ratings for corpus {cid!r}, arm {arm!r}.",
                )
            extra_dims = sorted(set(a_entry.keys()) - expected_dims)
            if extra_dims:
                raise BenchmarkError(
                    "BENCHMARK_INVALID_CHECKLIST",
                    f"Checklist ratings for {cid}/{arm} contain unknown dimensions: {extra_dims}",
                )
            arm_scores: Dict[str, float] = {}
            for dim in dims:
                val = a_entry.get(dim)
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise BenchmarkError(
                        "BENCHMARK_INVALID_CHECKLIST",
                        f"Checklist score for {cid}/{arm}/{dim} must be numeric in [1, 5].",
                    )
                fval = float(val)
                if not math.isfinite(fval) or fval < 1.0 or fval > 5.0:
                    raise BenchmarkError(
                        "BENCHMARK_INVALID_CHECKLIST",
                        f"Checklist score for {cid}/{arm}/{dim} out of [1, 5] range: {val!r}",
                    )
                arm_scores[dim] = round(fval, 2)
            validated_ratings[cid][arm] = arm_scores

    return {
        "schema_version": str(data.get("schema_version") or "1.0"),
        "scale": str(data.get("scale") or "1-5"),
        "rater_count": rater_count,
        "single_rater_limitation": single_rater,
        "methodology_note": note.strip(),
        "dimensions": list(dims),
        "ratings": validated_ratings,
    }


def _validate_storyboard_structure(sb_plain: Any, *, ctx: str) -> Dict[str, Any]:
    """Validate minimal storyboard structural invariants before metric & layout evaluation."""
    if not isinstance(sb_plain, dict):
        raise BenchmarkError("BENCHMARK_INVALID_STORYBOARD", f"Storyboard YAML root must be a mapping ({ctx}).")
    chapters = sb_plain.get("chapters")
    if not isinstance(chapters, list):
        raise BenchmarkError("BENCHMARK_INVALID_STORYBOARD", f"Storyboard `chapters` must be a list ({ctx}).")
    for ch_idx, ch in enumerate(chapters):
        if not isinstance(ch, dict):
            raise BenchmarkError(
                "BENCHMARK_INVALID_STORYBOARD",
                f"Storyboard chapter[{ch_idx}] must be a mapping ({ctx}).",
            )
        ch_id = ch.get("chapter_id")
        if not isinstance(ch_id, str) or not ch_id.strip():
            raise BenchmarkError(
                "BENCHMARK_INVALID_STORYBOARD",
                f"Storyboard chapter[{ch_idx}] missing non-empty string `chapter_id` ({ctx}).",
            )
        beats = ch.get("beats")
        if not isinstance(beats, list):
            raise BenchmarkError(
                "BENCHMARK_INVALID_STORYBOARD",
                f"Storyboard chapter {ch_id!r} `beats` must be a list ({ctx}).",
            )
        for b_idx, bt in enumerate(beats):
            if not isinstance(bt, dict):
                raise BenchmarkError(
                    "BENCHMARK_INVALID_STORYBOARD",
                    f"Storyboard chapter {ch_id!r} beat[{b_idx}] must be a mapping ({ctx}).",
                )
            b_id = bt.get("beat_id")
            if not isinstance(b_id, str) or not b_id.strip():
                raise BenchmarkError(
                    "BENCHMARK_INVALID_STORYBOARD",
                    f"Storyboard chapter {ch_id!r} beat[{b_idx}] missing non-empty string `beat_id` ({ctx}).",
                )
            payload = bt.get("payload")
            if payload is not None and not isinstance(payload, dict):
                raise BenchmarkError(
                    "BENCHMARK_INVALID_STORYBOARD",
                    f"Storyboard {ch_id}/{b_id} `payload` must be a mapping ({ctx}).",
                )
    return sb_plain


def _extract_containment_items(payload: Dict[str, Any]) -> Tuple[List[str], bool, bool]:
    """Return `(body_items, is_exempt_evidence_doc, should_evaluate)` matching Stage-3 `validate_beat_containment`.

    - `editorial_card`: strictly `payload["bullets"]` (`should_evaluate=True`).
    - `split_compare`: strictly `payload["left_items"] + payload["right_items"]` (`should_evaluate=True`).
    - `evidence_doc`: exempt ONLY when `quote_body` is a valid non-empty string and no
      non-schema extra body keys are smuggled in; malformed `evidence_doc` is NOT exempt
      and is evaluated against its string fields (`should_evaluate=True`, `is_exempt=False`).
    - Other primitives (`data_chart`, `timeline_cycle`, `media_stage`): not subject to
      3-gram containment (`should_evaluate=False`, matching Stage-3).
    """
    prim = str(payload.get("primitive") or "")
    if prim == "evidence_doc":
        quote_body = payload.get("quote_body")
        allowed_evidence_keys = {"primitive", "source_title", "quote_body", "citation_note", "highlight_terms"}
        extra_keys = set(payload.keys()) - allowed_evidence_keys
        if isinstance(quote_body, str) and quote_body.strip() and not extra_keys:
            return [], True, False
        # Malformed or field-smuggling evidence_doc cannot claim exemption
        fallback_items: List[str] = []
        for k, v in payload.items():
            if k in ("primitive", "quote_body"):
                continue
            if isinstance(v, str) and v.strip():
                fallback_items.append(v)
            elif isinstance(v, list):
                fallback_items.extend(str(x) for x in v if isinstance(x, str) and x.strip())
        return fallback_items, False, True

    if prim == "editorial_card":
        raw_bullets = payload.get("bullets") or []
        items = [str(b) for b in raw_bullets if isinstance(b, str) and b.strip()] if isinstance(raw_bullets, list) else []
        return items, False, True

    if prim == "split_compare":
        items = []
        for key in ("left_items", "right_items"):
            raw_list = payload.get(key) or []
            if isinstance(raw_list, list):
                items.extend(str(x) for x in raw_list if isinstance(x, str) and x.strip())
        return items, False, True

    return [], False, False


def _extract_rendered_payload_text(payload: Dict[str, Any]) -> List[str]:
    """Extract ONLY visually rendered text fields from a storyboard payload (excludes `source_quotes` & arbitrary keys)."""
    prim = str(payload.get("primitive") or "")
    out: List[str] = []

    def _add_str(val: Any) -> None:
        if isinstance(val, str) and val.strip():
            out.append(val)

    def _add_str_list(val: Any) -> None:
        if isinstance(val, list):
            for item in val:
                _add_str(item)

    if prim == "editorial_card":
        _add_str(payload.get("title"))
        _add_str(payload.get("subtitle"))
        _add_str_list(payload.get("bullets"))
    elif prim == "split_compare":
        _add_str(payload.get("title"))
        _add_str(payload.get("left_heading"))
        _add_str(payload.get("right_heading"))
        _add_str_list(payload.get("left_items"))
        _add_str_list(payload.get("right_items"))
    elif prim == "evidence_doc":
        _add_str(payload.get("source_title"))
        _add_str(payload.get("quote_body"))
        _add_str(payload.get("citation_note"))
    elif prim == "data_chart":
        _add_str(payload.get("title"))
        _add_str(payload.get("subtitle"))
        _add_str(payload.get("unit"))
        _add_str(payload.get("source_note"))
        data_rows = payload.get("data")
        if isinstance(data_rows, list):
            for row in data_rows:
                if isinstance(row, dict):
                    _add_str(row.get("label"))
                    val = row.get("value")
                    if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                        out.append(str(val))
    elif prim == "timeline_cycle":
        _add_str(payload.get("title"))
        nodes = payload.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if isinstance(node, dict):
                    _add_str(node.get("label"))
                    _add_str(node.get("year"))
                    _add_str(node.get("title"))
                    _add_str(node.get("detail"))
    elif prim == "media_stage":
        _add_str(payload.get("title"))
        _add_str(payload.get("caption"))
    return out


def _collect_all_arm_text(script_md: str, sb_plain: Dict[str, Any]) -> str:
    """Collect spoken script + whitelisted rendered card text (never raw `json.dumps` or `source_quotes`)."""
    chunks = [script_md]
    for ch in sb_plain.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        for bt in ch.get("beats") or []:
            if not isinstance(bt, dict):
                continue
            payload = bt.get("payload") or {}
            if isinstance(payload, dict):
                chunks.extend(_extract_rendered_payload_text(payload))
    return "\n".join(chunks)


def _token_matches_text(token: str, text: str) -> bool:
    """Boundary-aware and local-negation-aware token check to prevent substring/negation false positives."""
    if not token:
        return False
    prefix_re = ""
    suffix_re = ""
    if token[0].isdigit():
        prefix_re = r"(?<![0-9.])"
    elif token[0].isascii() and token[0].isalpha():
        prefix_re = r"(?<![A-Za-z0-9])"

    if token[-1].isdigit():
        suffix_re = r"(?![0-9]|\.[0-9])"
    elif token[-1] == "%":
        suffix_re = r"(?![0-9])"
    elif token[-1].isascii() and token[-1].isalpha():
        suffix_re = r"(?![A-Za-z0-9])"

    pattern = re.compile(prefix_re + re.escape(token) + suffix_re)
    for m in pattern.finditer(text):
        # Inspect local same-clause prefix (up to 48 chars before match) for negation cues
        raw_prefix = text[max(0, m.start() - 48) : m.start()]
        local_prefix = _CLAUSE_SPLIT_RE.split(raw_prefix)[-1]
        if _NEGATION_CUE_RE.search(local_prefix):
            continue
        return True
    return False


def _evaluate_fact_fidelity(
    *,
    ground_truth: Dict[str, Any],
    script_md: str,
    sb_plain: Dict[str, Any],
    source_md: str,
) -> Dict[str, Any]:
    facts = ground_truth.get("facts")
    if not isinstance(facts, list) or not facts:
        raise BenchmarkError("BENCHMARK_INVALID_GROUND_TRUTH", "ground_truth.json must contain a non-empty `facts` list.")

    combined = _collect_all_arm_text(script_md, sb_plain)
    verified = 0
    details: List[Dict[str, Any]] = []
    for f in facts:
        if not isinstance(f, dict) or not isinstance(f.get("expected_tokens"), list) or not f["expected_tokens"]:
            raise BenchmarkError("BENCHMARK_INVALID_GROUND_TRUTH", f"Invalid fact entry in ground_truth.json: {f!r}")
        tokens = [str(tok) for tok in f["expected_tokens"]]
        matched = all(_token_matches_text(tok, combined) for tok in tokens)
        if matched:
            verified += 1
        details.append(
            {
                "id": str(f.get("id") or ""),
                "category": str(f.get("category") or "fact"),
                "matched": matched,
                "expected_tokens": tokens,
            }
        )

    # Also verify every `data_chart` primitive through real Stage-3 `validate_data_chart_grounding`
    total_charts = 0
    grounded_charts = 0
    chart_errors: List[str] = []
    for ch in sb_plain.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("chapter_id") or "")
        for bt in ch.get("beats") or []:
            if not isinstance(bt, dict):
                continue
            bid = str(bt.get("beat_id") or "")
            payload = bt.get("payload") or {}
            if isinstance(payload, dict) and payload.get("primitive") == "data_chart":
                total_charts += 1
                try:
                    validate_data_chart_grounding(
                        payload,
                        normalized_corpus=normalize_for_quote_match(source_md),
                        chapter_id=cid,
                        beat_id=bid,
                    )
                    grounded_charts += 1
                except StoryboardCompileError as exc:
                    chart_errors.append(str(exc))

    fact_fidelity_pct = round((verified / len(facts)) * 100.0, 2)
    chart_grounding_pct = round((grounded_charts / total_charts) * 100.0, 2) if total_charts > 0 else None
    return {
        "verified_facts": verified,
        "total_facts": len(facts),
        "fact_fidelity_pct": fact_fidelity_pct,
        "grounded_charts": grounded_charts,
        "total_charts": total_charts,
        "chart_grounding_pass_rate_pct": chart_grounding_pct,
        "chart_grounding_errors": chart_errors,
        "fact_details": details,
    }


def _evaluate_containment_and_layout(
    *,
    script_md: str,
    sb_plain: Dict[str, Any],
    script_compiled: Optional[Dict[str, Any]] = None,
    chars_per_sec: float = 4.8,
) -> Dict[str, Any]:
    try:
        parsed_chapters = parse_script_markdown(script_md)
    except ScriptCompileError as exc:
        raise BenchmarkError("BENCHMARK_INVALID_SCRIPT", str(exc)) from exc

    spoken_map: Dict[Tuple[str, str], str] = {}
    proper_nouns_map: Dict[Tuple[str, str], List[str]] = {}
    compiled_est_ms_map: Dict[Tuple[str, str], int] = {}

    # Prefer Stage-2 compiled `spoken`, `pron_overrides`, and `est_dur_ms` so Containment & short-beat
    # violations match Stage-2/Stage-3 100% identically (including style_cfg.target_chars_per_sec & TN).
    if isinstance(script_compiled, dict):
        for ch in script_compiled.get("chapters") or []:
            if not isinstance(ch, dict):
                continue
            ch_id = str(ch.get("chapter_id") or "")
            for bt in ch.get("beats") or []:
                if not isinstance(bt, dict):
                    continue
                b_id = str(bt.get("beat_id") or "")
                spoken_map[(ch_id, b_id)] = str(bt.get("spoken", ""))
                proper_nouns_map[(ch_id, b_id)] = [
                    str(ov["target"])
                    for ov in (bt.get("pron_overrides") or [])
                    if isinstance(ov, dict) and ov.get("target")
                ]
                raw_est = bt.get("est_dur_ms")
                if not isinstance(raw_est, bool) and isinstance(raw_est, (int, float)):
                    compiled_est_ms_map[(ch_id, b_id)] = int(raw_est)

    short_beat_count = 0
    total_beats = 0
    min_beat_dur_ms = round(MIN_VISUAL_CHANGE_S * 1000)
    for ch in parsed_chapters:
        for bt in ch.beats:
            total_beats += 1
            key = (ch.chapter_id, bt.beat_id)
            if key not in spoken_map:
                spoken_map[key] = bt.raw_text
            if key not in proper_nouns_map:
                proper_nouns_map[key] = []
            est_ms = compiled_est_ms_map.get(
                key,
                estimate_beat_duration_ms(bt.raw_text, chars_per_sec=chars_per_sec, speed=1.0),
            )
            if est_ms < min_beat_dur_ms and not bt.allow_fast:
                short_beat_count += 1

    ratios: List[float] = []
    pass_count = 0
    exempt_count = 0

    for ch in sb_plain.get("chapters") or []:
        cid = str(ch["chapter_id"])
        for bt in ch.get("beats") or []:
            bid = str(bt["beat_id"])
            payload = bt.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            prim = str(payload.get("primitive") or "")

            body_items, is_exempt, should_eval = _extract_containment_items(payload)
            if is_exempt:
                exempt_count += 1
                continue
            if should_eval:
                spoken = spoken_map.get((cid, bid), "")
                nouns = proper_nouns_map.get((cid, bid), [])
                if prim == "evidence_doc":
                    # Any non-exempt (malformed or field-smuggling) evidence_doc fails containment gate unconditionally
                    ratio = 1.0
                else:
                    ratio = compute_3gram_containment(body_items, spoken, proper_nouns=nouns)
                ratios.append(ratio)
                if ratio <= CONTAINMENT_THRESHOLD + 1e-12:
                    pass_count += 1

    if ratios:
        mean_ratio_pct = round((sum(ratios) / len(ratios)) * 100.0, 2)
        max_ratio_pct = round(max(ratios) * 100.0, 2)
        pass_rate_pct = round((pass_count / len(ratios)) * 100.0, 2)
    else:
        mean_ratio_pct = 0.0
        max_ratio_pct = 0.0
        pass_rate_pct = 100.0

    div_warnings = validate_layout_diversity(sb_plain.get("chapters") or [], strict=False)
    return {
        "beat_count": total_beats,
        "short_beat_violations": short_beat_count,
        "non_exempt_card_count": len(ratios),
        "exempt_evidence_doc_count": exempt_count,
        "containment_pass_count": pass_count,
        "containment_pass_rate_pct": pass_rate_pct,
        "mean_non_exempt_containment_pct": mean_ratio_pct,
        "max_non_exempt_containment_pct": max_ratio_pct,
        "layout_diversity_pass": len(div_warnings) == 0,
        "layout_diversity_warnings": div_warnings,
    }


def _evaluate_single_arm(
    *,
    corpus_id: str,
    arm: str,
    source_md: str,
    script_md: str,
    storyboard_yaml: str,
    ground_truth: Dict[str, Any],
    style_profile_dir: Optional[Path],
    checklist_scores: Dict[str, float],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    use_profile = style_profile_dir if arm == "knowflow_styled" else None

    style_cfg = resolve_script_style_config(profile_dir=use_profile)
    stage2_pass = False
    stage2_errors: List[str] = []
    script_compiled_dict: Optional[Dict[str, Any]] = None
    try:
        s2_res, _ = compile_script_markdown(
            script_md,
            job_id=f"bench_{corpus_id}_{arm}",
            style_profile_dir=use_profile,
            allow_fast_beat=False,
            auto_repair=False,
        )
        stage2_pass = True
        script_compiled_dict = s2_res.artifact
    except (ScriptCompileError, ValueError) as exc:
        stage2_errors.append(str(exc))

    stage3_pass = False
    stage3_errors: List[str] = []
    compiled_for_containment: Optional[Dict[str, Any]] = script_compiled_dict
    if script_compiled_dict is not None:
        try:
            compile_storyboard_yaml(
                storyboard_yaml,
                script_compiled=script_compiled_dict,
                job_id=f"bench_{corpus_id}_{arm}",
                source_text=source_md,
                style_profile_dir=use_profile,
                auto_repair=False,
                save_backup=False,
                strict_diversity=False,
            )
            stage3_pass = True
        except (StoryboardCompileError, ValueError) as exc:
            stage3_errors.append(str(exc))
    else:
        # Still parse storyboard to report exact Stage-3 gate errors even when Stage-2 failed
        try:
            s2_relaxed, _ = compile_script_markdown(
                script_md,
                job_id=f"bench_{corpus_id}_{arm}_relaxed",
                style_profile_dir=use_profile,
                allow_fast_beat=True,
                auto_repair=False,
            )
            compiled_for_containment = s2_relaxed.artifact
            compile_storyboard_yaml(
                storyboard_yaml,
                script_compiled=s2_relaxed.artifact,
                job_id=f"bench_{corpus_id}_{arm}",
                source_text=source_md,
                style_profile_dir=use_profile,
                auto_repair=False,
                save_backup=False,
                strict_diversity=False,
            )
            stage3_pass = True
        except (ScriptCompileError, StoryboardCompileError, ValueError) as exc:
            stage3_errors.append(str(exc))

    try:
        _, rt_doc = _parse_storyboard_yaml_rt(storyboard_yaml)
    except StoryboardCompileError as exc:
        raise BenchmarkError("BENCHMARK_INVALID_STORYBOARD", str(exc)) from exc
    sb_plain = _validate_storyboard_structure(_to_plain_data(rt_doc), ctx=f"{corpus_id}/{arm}")

    fidelity = _evaluate_fact_fidelity(
        ground_truth=ground_truth,
        script_md=script_md,
        sb_plain=sb_plain,
        source_md=source_md,
    )
    containment = _evaluate_containment_and_layout(
        script_md=script_md,
        sb_plain=sb_plain,
        script_compiled=compiled_for_containment,
        chars_per_sec=style_cfg.target_chars_per_sec,
    )

    mean_human = round(sum(checklist_scores.values()) / len(checklist_scores), 2)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    digest = hashlib.sha256(
        (source_md + "\n---\n" + script_md + "\n---\n" + storyboard_yaml).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "arm": arm,
        "corpus_id": corpus_id,
        "engineering": {
            "stage2_compile_pass": stage2_pass,
            "stage3_compile_pass": stage3_pass,
            "end_to_end_pass": bool(stage2_pass and stage3_pass),
            "stage2_error_count": len(stage2_errors),
            "stage3_error_count": len(stage3_errors),
            "stage2_errors": stage2_errors,
            "stage3_errors": stage3_errors,
            "beat_count": containment["beat_count"],
            "short_beat_violations": containment["short_beat_violations"],
            "layout_diversity_pass": containment["layout_diversity_pass"],
            "layout_diversity_warnings": containment["layout_diversity_warnings"],
            "style_profile_applied": bool(use_profile is not None),
            "effective_visual_change_s": style_cfg.effective_visual_change_s,
            "rhythm_clamped_to_floor": bool(
                style_cfg.estimated_visual_change_s is not None
                and style_cfg.estimated_visual_change_s < MIN_VISUAL_CHANGE_S
            ),
            "elapsed_ms": elapsed_ms,
            "input_digest": digest,
        },
        "fidelity": fidelity,
        "containment": {
            "non_exempt_card_count": containment["non_exempt_card_count"],
            "exempt_evidence_doc_count": containment["exempt_evidence_doc_count"],
            "containment_pass_count": containment["containment_pass_count"],
            "containment_pass_rate_pct": containment["containment_pass_rate_pct"],
            "mean_non_exempt_containment_pct": containment["mean_non_exempt_containment_pct"],
            "max_non_exempt_containment_pct": containment["max_non_exempt_containment_pct"],
        },
        "human_checklist": {
            "mean_score_5pt": mean_human,
            "dimensions": dict(checklist_scores),
        },
    }


def _aggregate_arm(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        raise BenchmarkError("BENCHMARK_EMPTY", "No corpus records to aggregate.")
    e2e_pass_rate = round(sum(1 for r in records if r["engineering"]["end_to_end_pass"]) / n * 100.0, 2)
    s2_pass_rate = round(sum(1 for r in records if r["engineering"]["stage2_compile_pass"]) / n * 100.0, 2)
    s3_pass_rate = round(sum(1 for r in records if r["engineering"]["stage3_compile_pass"]) / n * 100.0, 2)
    short_beats = sum(r["engineering"]["short_beat_violations"] for r in records)
    div_pass_rate = round(sum(1 for r in records if r["engineering"]["layout_diversity_pass"]) / n * 100.0, 2)

    verified_facts = sum(r["fidelity"]["verified_facts"] for r in records)
    total_facts = sum(r["fidelity"]["total_facts"] for r in records)
    fact_fidelity_pct = round((verified_facts / total_facts) * 100.0, 2) if total_facts > 0 else 0.0

    grounded_charts = sum(r["fidelity"]["grounded_charts"] for r in records)
    total_charts = sum(r["fidelity"]["total_charts"] for r in records)
    chart_grounding_pct = round((grounded_charts / total_charts) * 100.0, 2) if total_charts > 0 else None

    c_pass = sum(r["containment"]["containment_pass_count"] for r in records)
    c_total = sum(r["containment"]["non_exempt_card_count"] for r in records)
    containment_pass_rate_pct = round((c_pass / c_total) * 100.0, 2) if c_total > 0 else 100.0
    mean_containment_pct = round(
        sum(r["containment"]["mean_non_exempt_containment_pct"] for r in records) / n, 2
    )
    mean_human = round(sum(r["human_checklist"]["mean_score_5pt"] for r in records) / n, 2)

    return {
        "corpora_count": n,
        "stage2_compile_pass_rate_pct": s2_pass_rate,
        "stage3_compile_pass_rate_pct": s3_pass_rate,
        "end_to_end_pass_rate_pct": e2e_pass_rate,
        "total_short_beat_violations": short_beats,
        "layout_diversity_pass_rate_pct": div_pass_rate,
        "verified_facts": verified_facts,
        "total_facts": total_facts,
        "fact_fidelity_pct": fact_fidelity_pct,
        "grounded_charts": grounded_charts,
        "total_charts": total_charts,
        "chart_grounding_pass_rate_pct": chart_grounding_pct,
        "containment_pass_rate_pct": containment_pass_rate_pct,
        "mean_non_exempt_containment_pct": mean_containment_pct,
        "human_checklist_mean_5pt": mean_human,
    }


def _fmt_opt_pct(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.1f}%"


def render_benchmark_markdown(report: Dict[str, Any]) -> str:
    """Render structured benchmark report dict into concise publication-ready Markdown."""
    agg_kf = report["aggregate"]["knowflow_styled"]
    agg_nv = report["aggregate"]["naive_baseline"]
    chk = report["human_checklist_meta"]

    kf_cg = agg_kf["chart_grounding_pass_rate_pct"]
    nv_cg = agg_nv["chart_grounding_pass_rate_pct"]
    cg_delta = "N/A" if (kf_cg is None or nv_cg is None) else f"{kf_cg - nv_cg:+.1f} pp"
    profile_name = _md_escape_cell(report["style_profile"]["profile_name"])
    note_safe = _md_escape_cell(chk["methodology_note"])

    lines: List[str] = [
        "# KnowFlow Studio 3-Domain Public Corpus Benchmark Report",
        "",
        f"- **Generated at**: `{report['generated_at']}`",
        f"- **Execution mode**: `{report['execution_mode']}` (deterministic Stage-2/Stage-3 compilers & gate calculators on fixed public corpora; no live LLM API calls)",
        f"- **Style profile applied (`knowflow_styled`)**: `{profile_name}` (`estimated_visual_change_s={report['style_profile']['estimated_visual_change_s']}s` -> clamped `effective_visual_change_s={report['style_profile']['effective_visual_change_s']}s`)",
        f"- **Human checklist caveat**: `single_rater_limitation={chk['single_rater_limitation']}` (`rater_count={chk['rater_count']}`) — {note_safe}",
        "",
        "## Aggregate Comparison: KnowFlow (`--style-profile`) vs Naive Baseline",
        "",
        "| Metric | KnowFlow (`--style-profile`) | Naive Baseline | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| End-to-End Compile Gate Pass Rate | {agg_kf['end_to_end_pass_rate_pct']:.1f}% | {agg_nv['end_to_end_pass_rate_pct']:.1f}% | {agg_kf['end_to_end_pass_rate_pct'] - agg_nv['end_to_end_pass_rate_pct']:+.1f} pp |",
        f"| Short-Beat Violations (`< 3.5s`) | {agg_kf['total_short_beat_violations']} | {agg_nv['total_short_beat_violations']} | {agg_kf['total_short_beat_violations'] - agg_nv['total_short_beat_violations']:+d} |",
        f"| Layout Diversity Pass Rate | {agg_kf['layout_diversity_pass_rate_pct']:.1f}% | {agg_nv['layout_diversity_pass_rate_pct']:.1f}% | {agg_kf['layout_diversity_pass_rate_pct'] - agg_nv['layout_diversity_pass_rate_pct']:+.1f} pp |",
        f"| Numeric / Historical Fact Fidelity | {agg_kf['fact_fidelity_pct']:.1f}% ({agg_kf['verified_facts']}/{agg_kf['total_facts']}) | {agg_nv['fact_fidelity_pct']:.1f}% ({agg_nv['verified_facts']}/{agg_nv['total_facts']}) | {agg_kf['fact_fidelity_pct'] - agg_nv['fact_fidelity_pct']:+.1f} pp |",
        f"| `data_chart` Grounding Pass Rate | {_fmt_opt_pct(kf_cg)} ({agg_kf['grounded_charts']}/{agg_kf['total_charts']}) | {_fmt_opt_pct(nv_cg)} ({agg_nv['grounded_charts']}/{agg_nv['total_charts']}) | {cg_delta} |",
        f"| 3-gram Containment Gate Pass Rate (`<= 60%`) | {agg_kf['containment_pass_rate_pct']:.1f}% | {agg_nv['containment_pass_rate_pct']:.1f}% | {agg_kf['containment_pass_rate_pct'] - agg_nv['containment_pass_rate_pct']:+.1f} pp |",
        f"| Mean Non-Exempt 3-gram Containment (lower is better) | {agg_kf['mean_non_exempt_containment_pct']:.1f}% | {agg_nv['mean_non_exempt_containment_pct']:.1f}% | {agg_kf['mean_non_exempt_containment_pct'] - agg_nv['mean_non_exempt_containment_pct']:+.1f} pp |",
        f"| Structured Human Checklist Mean (1–5, single-rater) | {agg_kf['human_checklist_mean_5pt']:.2f} | {agg_nv['human_checklist_mean_5pt']:.2f} | {agg_kf['human_checklist_mean_5pt'] - agg_nv['human_checklist_mean_5pt']:+.2f} |",
        "",
        "## Per-Domain Breakdown",
        "",
        "| Domain | Arm | E2E Pass | Layout Diversity | Fact Fidelity | Chart Grounding | Containment Pass (`<=60%`) | Mean Containment | Human Checklist (1–5) |",
        "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for c in report["corpora"]:
        domain = _md_escape_cell(c["domain"])
        cid_safe = _md_escape_cell(c["corpus_id"])
        for arm_key, arm_label in (("knowflow_styled", "KnowFlow (`--style-profile`)"), ("naive_baseline", "Naive Baseline")):
            r = c["arms"][arm_key]
            e2e = "PASS" if r["engineering"]["end_to_end_pass"] else "FAIL"
            div_ok = "PASS" if r["engineering"]["layout_diversity_pass"] else "FAIL"
            lines.append(
                f"| {domain} (`{cid_safe}`) | {arm_label} | {e2e} | {div_ok} | "
                f"{r['fidelity']['fact_fidelity_pct']:.1f}% | "
                f"{_fmt_opt_pct(r['fidelity']['chart_grounding_pass_rate_pct'])} | "
                f"{r['containment']['containment_pass_rate_pct']:.1f}% | "
                f"{r['containment']['mean_non_exempt_containment_pct']:.1f}% | "
                f"{r['human_checklist']['mean_score_5pt']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Methodology & Limitations",
            "",
            "1. **Fixed Public Corpora**: All 3 domains (`01_economics_data`, `02_history_timeline`, `03_social_science_lit`) use fixed public-domain / textbook-verified source texts stored under `benchmarks/corpus/`.",
            "2. **Deterministic Gate Engine**: Every arm is compiled and scored through KnowFlow's real Stage-2 (`s2_script_compiler.py`) and Stage-3 (`s3_storyboard_compiler.py`) compilers, `validate_data_chart_grounding`, `validate_layout_diversity`, and `compute_3gram_containment` (matching Stage-3 `validate_beat_containment` and explicitly exempting valid `evidence_doc.quote_body`).",
            f"3. **Single-Rater Limitation**: Human checklist ratings (`1–5` across 5 dimensions) are recorded by a single evaluator (`rater_count={chk['rater_count']}`, `single_rater_limitation={chk['single_rater_limitation']}`). They provide structured qualitative context rather than a statistically powered multi-rater user study.",
            "4. **Static Offline Fixtures (`benchmark_v1` Scope)**: The checked-in cases under `benchmarks/cases/` (including the Naive Baseline's 0.0% fact fidelity) are hand-authored static offline control fixtures designed to verify deterministic compiler-gate discrimination and scoring reproducibility. Before publishing comparative claims about live model or system quality, replace these static fixtures with paired live LLM generations.",
            "",
        ]
    )
    return "\n".join(lines)


def run_benchmark_suite(
    *,
    benchmarks_dir: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    style_profile_dir: Optional[Path | str] = None,
    corpus_ids: Optional[Sequence[str]] = None,
    lock_timeout: float = 30.0,
) -> Dict[str, Any]:
    """Run the fixed 3-domain benchmark harness and optionally write JSON/Markdown reports."""
    if isinstance(lock_timeout, bool) or not isinstance(lock_timeout, (int, float)):
        raise BenchmarkError("BENCHMARK_INVALID_ARGUMENT", "lock_timeout must be a positive finite number.")
    lock_to = float(lock_timeout)
    if not math.isfinite(lock_to) or lock_to <= 0.0 or lock_to > 600.0:
        raise BenchmarkError("BENCHMARK_INVALID_ARGUMENT", f"lock_timeout must be in (0, 600], got {lock_timeout!r}")

    bdir = Path(benchmarks_dir) if benchmarks_dir is not None else DEFAULT_BENCHMARKS_DIR
    sdir = Path(style_profile_dir) if style_profile_dir is not None else (bdir / "style_profile")

    # Validate selected corpus IDs fail-fast
    if corpus_ids is None:
        selected: List[str] = list(BENCHMARK_CORPORA)
    else:
        if not corpus_ids:
            raise BenchmarkError("BENCHMARK_INVALID_ARGUMENT", "corpus_ids cannot be empty.")
        selected = []
        seen = set()
        for raw_cid in corpus_ids:
            if not isinstance(raw_cid, str) or raw_cid not in BENCHMARK_CORPORA:
                raise BenchmarkError(
                    "BENCHMARK_UNKNOWN_CORPUS",
                    f"Unknown corpus_id {raw_cid!r}; expected one of {list(BENCHMARK_CORPORA)}.",
                )
            if raw_cid not in seen:
                seen.add(raw_cid)
                selected.append(raw_cid)

    # Pre-flight symlink & path validation on input directories AND style profile YAML files
    try:
        _check_path_and_ancestors_not_symlink(bdir, label="benchmarks_dir")
        if not bdir.is_dir():
            raise BenchmarkError("BENCHMARK_DIR_NOT_FOUND", f"benchmarks_dir not found: {bdir}")
        _check_path_and_ancestors_not_symlink(sdir, label="style_profile_dir")
        if not sdir.is_dir():
            raise BenchmarkError("BENCHMARK_DIR_NOT_FOUND", f"style_profile_dir not found: {sdir}")
        for profile_name in ("writing_style.yaml", "visual_rhythm.yaml"):
            pf = sdir / profile_name
            if pf.exists() or pf.is_symlink():
                _check_path_and_ancestors_not_symlink(pf, label=f"style_profile/{profile_name}")
                if pf.is_file() and pf.stat().st_size > MAX_BENCHMARK_FILE_BYTES:
                    raise BenchmarkError(
                        "BENCHMARK_FILE_TOO_LARGE",
                        f"Style profile file exceeds {MAX_BENCHMARK_FILE_BYTES} bytes limit: {profile_name}",
                    )
    except BenchmarkError:
        raise
    except RefManifestError as exc:
        raise BenchmarkError(exc.code, exc.message) from exc
    except OSError as exc:
        raise BenchmarkError("BENCHMARK_IO_ERROR", f"Cannot access benchmark directories: {exc}") from exc

    # Pre-flight validation on output_dir BEFORE running benchmark computations
    out_root: Optional[Path] = None
    json_path: Optional[Path] = None
    md_path: Optional[Path] = None
    lock_path: Optional[Path] = None
    if output_dir is not None:
        out_root = Path(output_dir)
        json_path = out_root / "benchmark_report.json"
        md_path = out_root / "benchmark_report.md"
        lock_path = out_root / ".knowflow_bench.lock"
        try:
            _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
            if out_root.exists() and not out_root.is_dir():
                raise BenchmarkError("BENCHMARK_INVALID_OUTPUT_PATH", f"output_dir is not a directory: {out_root}")
            for p_chk in (json_path, md_path, lock_path):
                _check_path_and_ancestors_not_symlink(p_chk, label=p_chk.name)
                if p_chk.exists() and p_chk.is_dir():
                    raise BenchmarkError(
                        "BENCHMARK_INVALID_OUTPUT_PATH",
                        f"Cannot overwrite existing directory as output file: {p_chk}",
                    )
        except BenchmarkError:
            raise
        except RefManifestError as exc:
            raise BenchmarkError(exc.code, exc.message) from exc
        except OSError as exc:
            raise BenchmarkError("BENCHMARK_IO_ERROR", f"Cannot validate output_dir {out_root}: {exc}") from exc

    checklist_raw = _safe_read_json(bdir / "human_checklist.json", label="human_checklist.json")
    checklist = _validate_human_checklist(checklist_raw, selected, allowed_corpus_ids=BENCHMARK_CORPORA)

    style_cfg = resolve_script_style_config(profile_dir=sdir)

    corpora_results: List[Dict[str, Any]] = []
    kf_records: List[Dict[str, Any]] = []
    nv_records: List[Dict[str, Any]] = []

    for cid in selected:
        source_md = _safe_read_text(bdir / "corpus" / f"{cid}.md", label=f"corpus/{cid}.md")
        case_dir = bdir / "cases" / cid
        gt = _safe_read_json(case_dir / "ground_truth.json", label=f"cases/{cid}/ground_truth.json")
        kf_script = _safe_read_text(case_dir / "knowflow_script.md", label=f"cases/{cid}/knowflow_script.md")
        kf_sb = _safe_read_text(case_dir / "knowflow_storyboard.yaml", label=f"cases/{cid}/knowflow_storyboard.yaml")
        nv_script = _safe_read_text(case_dir / "naive_script.md", label=f"cases/{cid}/naive_script.md")
        nv_sb = _safe_read_text(case_dir / "naive_storyboard.yaml", label=f"cases/{cid}/naive_storyboard.yaml")

        kf_res = _evaluate_single_arm(
            corpus_id=cid,
            arm="knowflow_styled",
            source_md=source_md,
            script_md=kf_script,
            storyboard_yaml=kf_sb,
            ground_truth=gt,
            style_profile_dir=sdir,
            checklist_scores=checklist["ratings"][cid]["knowflow_styled"],
        )
        nv_res = _evaluate_single_arm(
            corpus_id=cid,
            arm="naive_baseline",
            source_md=source_md,
            script_md=nv_script,
            storyboard_yaml=nv_sb,
            ground_truth=gt,
            style_profile_dir=None,
            checklist_scores=checklist["ratings"][cid]["naive_baseline"],
        )
        kf_records.append(kf_res)
        nv_records.append(nv_res)
        corpora_results.append(
            {
                "corpus_id": cid,
                "domain": str(gt.get("domain") or cid),
                "arms": {
                    "knowflow_styled": kf_res,
                    "naive_baseline": nv_res,
                },
            }
        )

    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": _utc_now_iso(),
        "execution_mode": "offline_deterministic",
        "style_profile": {
            "profile_name": style_cfg.profile_name,
            "estimated_visual_change_s": style_cfg.estimated_visual_change_s,
            "effective_visual_change_s": style_cfg.effective_visual_change_s,
            "floor_min_visual_change_s": MIN_VISUAL_CHANGE_S,
        },
        "human_checklist_meta": {
            "scale": checklist["scale"],
            "rater_count": checklist["rater_count"],
            "single_rater_limitation": checklist["single_rater_limitation"],
            "methodology_note": checklist["methodology_note"],
            "dimensions": checklist["dimensions"],
        },
        "corpora": corpora_results,
        "aggregate": {
            "knowflow_styled": _aggregate_arm(kf_records),
            "naive_baseline": _aggregate_arm(nv_records),
        },
    }

    md_text = render_benchmark_markdown(report)
    # Validate strict JSON serializability before touching disk
    json.dumps(report, ensure_ascii=False, allow_nan=False)

    if out_root is not None and json_path is not None and md_path is not None and lock_path is not None:
        try:
            _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
            out_root.mkdir(parents=True, exist_ok=True)
            _check_path_and_ancestors_not_symlink(out_root, label="output_dir")
            _check_path_and_ancestors_not_symlink(lock_path, label=".knowflow_bench.lock")
            lock = JobLock(lock_path, timeout=lock_to)
            with lock:
                for p_out in (json_path, md_path):
                    _check_path_and_ancestors_not_symlink(p_out, label=p_out.name)
                    if p_out.exists() and p_out.is_dir():
                        raise BenchmarkError(
                            "BENCHMARK_INVALID_OUTPUT_PATH",
                            f"Cannot overwrite existing directory as output file: {p_out}",
                        )
                atomic_write_json(json_path, report)
                atomic_write_text(md_path, md_text)
        except BenchmarkError:
            raise
        except RefManifestError as exc:
            raise BenchmarkError(exc.code, exc.message) from exc
        except JobLockTimeoutError as exc:
            raise BenchmarkError("BENCHMARK_LOCK_TIMEOUT", str(exc)) from exc
        except OSError as exc:
            raise BenchmarkError("BENCHMARK_IO_ERROR", f"Failed writing benchmark outputs: {exc}") from exc

        report["output_paths"] = {
            "json": str(json_path),
            "markdown": str(md_path),
        }

    return report
