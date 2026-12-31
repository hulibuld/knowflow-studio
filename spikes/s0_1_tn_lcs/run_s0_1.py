"""Spike 0 — S0-1 Benchmark & Live Verification Runner.

Runs the required 200-char historical/data sample containing:
  大宛, 重耳, 翻了近三倍, 2025年, 2025元, 1/3, GPT-4
plus {{say:...}} and {{pron:...}} overrides.

Execution modes:
  1. Offline synthetic contract check (default, NEVER marks Gate -1 passed):
       python3 -m spikes.s0_1_tn_lcs.run_s0_1 --mode phoneme_tags
  2. Live Gate -1 verification (local Qwen3-ForcedAligner on arm64/Linux + live Fish Audio):
       FISH_API_KEY=... python3 -m spikes.s0_1_tn_lcs.run_s0_1 --live --mode phoneme_tags --fish-model s1
     Defaults to normalize=False on Fish Audio so server-side TN does not conflict with local TN.
     Always exports .wav + .srt (beat-level) + .spans.srt for human-ear verification in VLC/IINA/QuickTime.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from .span_align import AlignerToken, SpanAlignInput, align_chapter_spans
from .srt_export import build_beat_srt, build_span_srt
from .tn import CompiledBeatScript, compile_beat_text, format_tn_summary, load_polyphone_lexicon
from .tts_format import FishMode, FormattedTTSBeat, format_beat_for_fish

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON = REPO_ROOT / "backend" / "assets" / "polyphones.yaml"
DEFAULT_FISH_HOST = "api.fish.audio"
DEFAULT_FISH_MODEL = "s1"
DEFAULT_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
_ALIGNABLE_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]")

AlignerMode = Literal["local", "remote"]

S0_1_BEATS: List[Tuple[str, str]] = [
    (
        "b01",
        "公元前138年，张骞奉命出使西域大宛，这一趟丝路探险前后历时十三年。",
    ),
    (
        "b02",
        "更早的春秋时期，晋国公子{{pron:重耳|chong2 er3}}流亡十九年，最终成就霸业。",
    ),
    (
        "b03",
        "从2020年到2025年，相关历史文献数字化规模翻了近三倍，覆盖率超过1/3。",
    ),
    (
        "b04",
        "以单卷典籍校勘成本为例，2025年平均仅需{{say:2025元|两千零二十五元}}，较十年前下降34.9%。",
    ),
    (
        "b05",
        "如今借助GPT-4等大模型辅助标点与考据，学者整理龟兹与吐蕃残卷的效率大幅跃升。",
    ),
]


def _wav_duration_ms(wav_path: Path) -> int:
    """Read audio duration in ms using ffprobe (handles IEEE float/extensible WAVs), falling back to wave."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                dur_sec = float(proc.stdout.strip())
                if dur_sec > 0:
                    return round(dur_sec * 1000)
            except ValueError:
                pass
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            raise RuntimeError(f"Invalid WAV sample rate in {wav_path}")
        return round(frames * 1000 / rate)


def _run_local_qwen3_aligner(
    wav_path: Path,
    align_ref_text: str,
    *,
    model_id: str = DEFAULT_ALIGNER_MODEL,
) -> Tuple[List[AlignerToken], int]:
    """Run Qwen3-ForcedAligner locally in-process (normalizes audio to 16kHz mono PCM when ffmpeg exists)."""
    try:
        import torch  # type: ignore
        from qwen_asr import Qwen3ForcedAligner  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Local Qwen3-ForcedAligner requires 'torch' and 'qwen-asr' in the active Python environment. "
            "Install them in a local venv (macOS arm64 / Linux x86_64) or pass --aligner-mode remote --aligner-url <endpoint>."
        ) from exc

    if torch.cuda.is_available():
        device_map = "cuda:0"
        dtype = torch.bfloat16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_map = "mps"
        dtype = torch.float16
    else:
        device_map = "cpu"
        dtype = torch.float32

    model = Qwen3ForcedAligner.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device_map,
    )

    dur_ms = _wav_duration_ms(wav_path)
    align_audio_path = wav_path
    tmp_wav: Optional[Path] = None
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        fd, tmp_name = tempfile.mkstemp(prefix="knowflow_16k_", suffix=".wav")
        os.close(fd)
        tmp_wav = Path(tmp_name)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(wav_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            align_audio_path = tmp_wav
        else:
            tmp_wav.unlink(missing_ok=True)
            tmp_wav = None

    try:
        results = model.align(
            audio=str(align_audio_path),
            text=align_ref_text,
            language="Chinese",
        )
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)

    if not results or not results[0]:
        raise RuntimeError("Qwen3-ForcedAligner returned empty alignment output.")

    toks: List[AlignerToken] = []
    for item in results[0]:
        s_ms = round(float(item.start_time) * 1000)
        e_ms = round(float(item.end_time) * 1000)
        if e_ms < s_ms:
            e_ms = s_ms
        toks.append(AlignerToken(text=str(item.text), start_ms=s_ms, end_ms=e_ms))

    return toks, dur_ms


def _build_synthetic_aligner_tokens(
    formatted_beats: List[FormattedTTSBeat],
    *,
    char_ms: int = 183,
    pause_ms: int = 381,
    jitter_ms: int = 22,
    seed: int = 42,
) -> Tuple[List[AlignerToken], int, List[Tuple[str, int, int]]]:
    """Generate a synthetic aligner stream for OFFLINE unit contract verification ONLY."""
    rng = random.Random(seed)
    tokens: List[AlignerToken] = []
    ground_truth_beats: List[Tuple[str, int, int]] = []
    cursor_ms = 117

    for b_idx, fb in enumerate(formatted_beats):
        ref_text = fb.align_ref_text
        beat_start = cursor_ms
        i = 0
        while i < len(ref_text):
            ch = ref_text[i]
            if "\u4e00" <= ch <= "\u9fff":
                if ch == "等" and fb.beat_id == "b05":
                    cursor_ms += char_ms
                    i += 1
                    continue
                s = cursor_ms
                e = cursor_ms + char_ms
                js = max(0, s + rng.randint(-jitter_ms, jitter_ms))
                je = max(js + 40, e + rng.randint(-jitter_ms, jitter_ms))
                tokens.append(AlignerToken(text=ch, start_ms=js, end_ms=je))
                cursor_ms = e
                i += 1
            elif ch.isascii() and ch.isalnum():
                j = i
                while j < len(ref_text) and ref_text[j].isascii() and ref_text[j].isalnum():
                    j += 1
                word = ref_text[i:j]
                parts = [word[0], word[1:]] if len(word) >= 3 else [word]
                for p in parts:
                    dur = char_ms * len(p)
                    tokens.append(AlignerToken(text=p, start_ms=cursor_ms, end_ms=cursor_ms + dur))
                    cursor_ms += dur
                i = j
            else:
                if ch in "，、；":
                    cursor_ms += 113
                i += 1
        beat_end = cursor_ms
        ground_truth_beats.append((fb.beat_id, beat_start, beat_end))
        if b_idx < len(formatted_beats) - 1:
            cursor_ms += pause_ms

    chapter_audio_dur_ms = cursor_ms + 183
    return tokens, chapter_audio_dur_ms, ground_truth_beats


def _post_multipart_align(
    aligner_url: str,
    audio_bytes: bytes,
    align_ref_text: str,
    bearer_token: Optional[str] = None,
) -> Tuple[List[AlignerToken], int]:
    """Call knowflow align-server POST /align with UTF-8 multipart/form-data."""
    if not audio_bytes:
        raise RuntimeError("Cannot call align-server with empty audio payload.")
    parsed_url = urllib.parse.urlparse(aligner_url or "")
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise RuntimeError(f"Invalid align-server URL: {aligner_url!r}")
    boundary = f"----KnowFlowBoundary{uuid.uuid4().hex}"
    parts = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="align_ref_text"\r\n'
            "Content-Type: text/plain; charset=utf-8\r\n\r\n"
            f"{align_ref_text}\r\n"
        ).encode("utf-8"),
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="audio"; filename="chapter.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(aligner_url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"align-server HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"align-server network error: {exc.reason}") from exc
    if not isinstance(payload, dict) or "tokens" not in payload or "duration_ms" not in payload:
        raise RuntimeError("Invalid align-server JSON payload: missing 'tokens' or 'duration_ms'.")
    if not isinstance(payload["tokens"], list) or (align_ref_text.strip() and len(payload["tokens"]) == 0):
        raise RuntimeError("align-server returned empty tokens list for non-empty text.")
    dur_ms = int(payload["duration_ms"])
    if dur_ms <= 0:
        raise RuntimeError(f"Invalid align-server duration_ms: {dur_ms}")
    toks: List[AlignerToken] = []
    for t in payload["tokens"]:
        s_ms, e_ms = int(t["start_ms"]), int(t["end_ms"])
        if e_ms < s_ms:
            e_ms = s_ms
        toks.append(AlignerToken(text=str(t["text"]), start_ms=s_ms, end_ms=e_ms))
    return toks, dur_ms


def _call_fish_audio_tts(
    tts_text: str,
    *,
    api_key: str,
    api_base: str,
    model_header: str = DEFAULT_FISH_MODEL,
    normalize: bool = False,
    reference_id: Optional[str] = None,
) -> bytes:
    """Synthesize chapter audio via Fish Audio REST API (WAV output).

    Explicitly sends the `model` header (default 's1') and `normalize: False` so Fish Audio
    does not apply conflicting server-side TN on top of KnowFlow's deterministic TN spoken text.
    """
    if not tts_text.strip():
        raise RuntimeError("Cannot call Fish Audio TTS with empty text.")
    parsed_base = urllib.parse.urlparse(api_base or "")
    if parsed_base.scheme not in ("http", "https") or not parsed_base.netloc:
        raise RuntimeError(f"Invalid Fish Audio API base URL: {api_base!r}")
    endpoint = api_base.rstrip("/") + "/v1/tts"
    body_obj: dict = {"text": tts_text, "format": "wav", "normalize": normalize}
    if reference_id:
        body_obj["reference_id"] = reference_id
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model_header,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body_obj).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Fish Audio HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Fish Audio network error: {exc.reason}") from exc
    if len(data) < 44 or data[:4] != b"RIFF":
        raise RuntimeError("Fish Audio returned non-WAV payload (missing RIFF header).")
    return data


def run_s0_1(
    mode: FishMode = "phoneme_tags",
    fps: int = 30,
    *,
    live: bool = False,
    aligner_mode: AlignerMode = "local",
    aligner_url: Optional[str] = None,
    aligner_model: str = DEFAULT_ALIGNER_MODEL,
    fish_api_base: Optional[str] = None,
    reference_id: Optional[str] = None,
    fish_model: str = DEFAULT_FISH_MODEL,
    fish_normalize: bool = False,
    audio_file: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> dict:
    """Execute S0-1 offline contract check or live Gate -1 verification."""
    lexicon = load_polyphone_lexicon(DEFAULT_LEXICON)
    compiled: List[CompiledBeatScript] = [
        compile_beat_text(raw, chapter_id="ch01", beat_id=bid, lexicon=lexicon)
        for bid, raw in S0_1_BEATS
    ]
    formatted = [format_beat_for_fish(b, mode=mode) for b in compiled]

    beat_order = [f.beat_id for f in formatted]
    span_inputs = [
        SpanAlignInput(
            span_id=sp.span_id,
            beat_id=sp.beat_id,
            display_text=sp.display_text,
            align_ref_text=sp.align_ref_text,
        )
        for f in formatted
        for sp in f.spans
    ]

    gt_beats: Optional[List[Tuple[str, int, int]]] = None
    wav_path: Optional[Path] = None

    if live:
        effective_out = out_dir or (Path(__file__).resolve().parent / "output")
        effective_out.mkdir(parents=True, exist_ok=True)
        chapter_tts_text = "\n".join(f.tts_text for f in formatted)
        chapter_align_ref = "\n".join(f.align_ref_text for f in formatted)

        if audio_file is not None:
            wav_path = Path(audio_file)
            if not wav_path.exists():
                raise RuntimeError(f"--audio-file not found: {wav_path}")
            wav_bytes = wav_path.read_bytes()
        else:
            api_key = os.environ.get("FISH_API_KEY") or os.environ.get("FISH_AUDIO_API_KEY")
            if not api_key:
                raise RuntimeError("Missing FISH_API_KEY or FISH_AUDIO_API_KEY for --live mode.")
            resolved_base = fish_api_base or f"https://{DEFAULT_FISH_HOST}"
            wav_bytes = _call_fish_audio_tts(
                chapter_tts_text,
                api_key=api_key,
                api_base=resolved_base,
                model_header=fish_model,
                normalize=fish_normalize,
                reference_id=reference_id,
            )
            wav_path = effective_out / f"s0_1_live_{mode}.wav"
            wav_path.write_bytes(wav_bytes)

        if aligner_mode == "local":
            aligner_tokens, chapter_audio_dur_ms = _run_local_qwen3_aligner(
                wav_path, chapter_align_ref, model_id=aligner_model
            )
        elif aligner_mode == "remote":
            if not aligner_url:
                raise RuntimeError("Missing --aligner-url when --aligner-mode=remote.")
            aligner_tokens, chapter_audio_dur_ms = _post_multipart_align(
                aligner_url,
                wav_bytes,
                chapter_align_ref,
                bearer_token=os.environ.get("ALIGNER_BEARER_TOKEN"),
            )
        else:
            raise RuntimeError(f"Unsupported aligner_mode: {aligner_mode!r}")
    else:
        aligner_tokens, chapter_audio_dur_ms, gt_beats = _build_synthetic_aligner_tokens(formatted)

    chapter_visual_min_dur_ms = chapter_audio_dur_ms + 400

    res = align_chapter_spans(
        chapter_id="ch01",
        beat_order=beat_order,
        spans=span_inputs,
        aligner_tokens=aligner_tokens,
        chapter_audio_dur_ms=chapter_audio_dur_ms,
        chapter_visual_min_dur_ms=chapter_visual_min_dur_ms,
        fps=fps,
    )

    srt_beat_path: Optional[str] = None
    srt_span_path: Optional[str] = None
    if out_dir is not None or live:
        effective_out = out_dir or (Path(__file__).resolve().parent / "output")
        effective_out.mkdir(parents=True, exist_ok=True)
        prefix = f"s0_1_{'live' if live else 'offline'}_{mode}"
        beat_srt_file = effective_out / f"{prefix}.srt"
        span_srt_file = effective_out / f"{prefix}.spans.srt"
        beat_srt_file.write_text(build_beat_srt(res.beats, res.aligned_spans), encoding="utf-8")
        span_srt_file.write_text(build_span_srt(res.aligned_spans), encoding="utf-8")
        srt_beat_path = str(beat_srt_file)
        srt_span_path = str(span_srt_file)

    max_drift_ms_vs_synthetic_gt: Optional[int] = None
    if gt_beats is not None:
        max_drift_ms_vs_synthetic_gt = 0
        for slot, (_, gt_s, gt_e) in zip(res.beats, gt_beats):
            max_drift_ms_vs_synthetic_gt = max(
                max_drift_ms_vs_synthetic_gt,
                abs(slot.min_start_ms - gt_s),
                abs(slot.max_end_ms - gt_e),
            )

    naive_total_frames = sum(round(b.slot_dur_ms * fps / 1000) for b in res.beats)
    cumulative_total_frames = sum(b.frame_count for b in res.beats)
    expected_total_frames = round(res.chapter_slot_dur_ms * fps / 1000)

    non_punct_spans = [s for s in res.aligned_spans if _ALIGNABLE_CHAR_RE.search(s.align_ref_text)]
    zero_token_non_punct_spans = sum(1 for s in non_punct_spans if s.token_count == 0)
    mapped_spans_nonempty = sum(1 for s in non_punct_spans if s.token_count > 0 and s.end_ms > s.start_ms)
    span_nonempty_coverage = mapped_spans_nonempty / len(non_punct_spans) if non_punct_spans else 0.0

    # Strict auto-checks: NEVER ignore zero_frame_beats; NEVER claim drift passed when live GT is absent
    auto_checks_passed = (
        res.lcs_match_ratio >= 0.98
        and span_nonempty_coverage >= 0.98
        and zero_token_non_punct_spans == 0
        and res.zero_frame_beats == 0
        and not res.alignment_degraded
        and sum(b.slot_dur_ms for b in res.beats) == res.chapter_slot_dur_ms
        and cumulative_total_frames == expected_total_frames
        and (live or (max_drift_ms_vs_synthetic_gt is not None and max_drift_ms_vs_synthetic_gt < 120))
    )

    # Gate -1 (S0-1) requires BOTH live execution auto-checks AND human-ear verification of WAV+SRT!
    live_auto_checks_passed = bool(live and auto_checks_passed)
    gate_status_note = (
        "LIVE_AUTO_CHECKS_PASSED_AWAITING_HUMAN_EAR_VERIFY"
        if live_auto_checks_passed
        else (
            "OFFLINE_SYNTHETIC_ONLY_GATE_NOT_PASSED"
            if not live
            else "LIVE_AUTO_CHECKS_FAILED"
        )
    )

    return {
        "probe": "S0-1",
        "execution": f"live_{aligner_mode}" if live else "offline_synthetic",
        "mode": mode,
        "fish_params": {
            "model_header": fish_model,
            "normalize": fish_normalize,
            "reference_id_set": bool(reference_id),
        },
        "artifacts": {
            "wav_path": str(wav_path) if wav_path else None,
            "beat_srt_path": srt_beat_path,
            "span_srt_path": srt_span_path,
        },
        "char_count_display": sum(len(b.display) for b in compiled),
        "char_count_spoken": sum(len(b.spoken) for b in compiled),
        "tn_summary_markdown": format_tn_summary(compiled),
        "sample_backprojected_spans": [
            {
                "span_id": s.span_id,
                "display": s.display_text,
                "align_ref": s.align_ref_text,
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
            }
            for s in res.aligned_spans
            if s.display_text != s.align_ref_text
        ],
        "metrics": {
            "total_ref_tokens": res.total_ref_tokens,
            "matched_tokens": res.matched_tokens,
            "interpolated_tokens": res.interpolated_tokens,
            "inversion_demotions": res.inversion_demotions,
            "forward_jump_demotions": res.forward_jump_demotions,
            "zero_frame_beats": res.zero_frame_beats,
            "zero_token_non_punct_spans": zero_token_non_punct_spans,
            "lcs_match_ratio": round(res.lcs_match_ratio, 4),
            "interpolated_ratio": round(res.interpolated_ratio, 4),
            "span_nonempty_coverage": round(span_nonempty_coverage, 4),
            "max_drift_ms_vs_synthetic_gt": max_drift_ms_vs_synthetic_gt,
            "alignment_degraded": res.alignment_degraded,
            "chapter_audio_dur_ms": res.chapter_audio_dur_ms,
            "chapter_slot_dur_ms": res.chapter_slot_dur_ms,
            "breathing_tail_ms": res.breathing_tail_ms,
            "breathing_tail_frames": res.breathing_tail_frames,
            "sum_beat_slot_dur_ms": sum(b.slot_dur_ms for b in res.beats),
            "expected_total_frames": expected_total_frames,
            "cumulative_total_frames": cumulative_total_frames,
            "naive_total_frames": naive_total_frames,
            "cumulative_frame_drift": cumulative_total_frames - expected_total_frames,
            "naive_frame_drift": naive_total_frames - expected_total_frames,
        },
        "warnings": res.warnings,
        "offline_contract_passed": auto_checks_passed if not live else None,
        "live_auto_checks_passed": live_auto_checks_passed,
        "human_ear_verification_required": True,
        "gate_s0_1_passed": False,  # Only turns True after human-ear sign-off on live WAV+SRT
        "gate_status_note": gate_status_note,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Spike 0 S0-1 TN + Fish + Qwen3-ForcedAligner verification")
    parser.add_argument("--mode", choices=["phoneme_tags", "homophone_fallback"], default="phoneme_tags")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--live", action="store_true", help="Run live Fish Audio + real Qwen3-ForcedAligner")
    parser.add_argument("--aligner-mode", choices=["local", "remote"], default="local")
    parser.add_argument("--aligner-url", type=str, default=None)
    parser.add_argument("--aligner-model", type=str, default=DEFAULT_ALIGNER_MODEL)
    parser.add_argument("--fish-api-base", type=str, default=os.environ.get("FISH_API_BASE"))
    parser.add_argument("--reference-id", type=str, default=os.environ.get("FISH_REFERENCE_ID"))
    parser.add_argument("--fish-model", type=str, default=os.environ.get("FISH_MODEL", DEFAULT_FISH_MODEL))
    parser.add_argument(
        "--fish-normalize",
        action="store_true",
        help="Enable Fish Audio server-side normalize (default: False to avoid conflicting with local TN)",
    )
    parser.add_argument("--audio-file", type=str, default=None, help="Reuse existing WAV instead of calling Fish Audio")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None
    try:
        report = run_s0_1(
            mode=args.mode,
            fps=args.fps,
            live=args.live,
            aligner_mode=args.aligner_mode,
            aligner_url=args.aligner_url,
            aligner_model=args.aligner_model,
            fish_api_base=args.fish_api_base,
            reference_id=args.reference_id,
            fish_model=args.fish_model,
            fish_normalize=args.fish_normalize,
            audio_file=Path(args.audio_file) if args.audio_file else None,
            out_dir=out_path.parent if out_path else None,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== S0-1 TN Summary ===")
    print(report["tn_summary_markdown"])
    print("\n=== S0-1 Metrics ===")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"\nGATE_STATUS: {report['gate_status_note']}")
    if report["artifacts"]["beat_srt_path"]:
        print(f"SRT (Beat): {report['artifacts']['beat_srt_path']}")
    if args.live:
        return 0 if report["live_auto_checks_passed"] else 1
    return 0 if report["offline_contract_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
