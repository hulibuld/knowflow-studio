"""Stage 6b — 6 Named Mastering QA Checks for KnowFlow Studio.

Implements the exact 6-item QA threshold table from the locked architecture spec (v3.4):
1. av_sync_and_encoding     (|video_dur - audio_dur| < 50ms, yuv420p, CFR, +faststart) [FAIL]
2. master_loudness_and_peak (-17 <= I <= -15 LUFS, TP < -1.0 dBTP; dynamic -> WARN)   [FAIL / WARN]
3. black_frame_and_silence  (unplanned black > 200ms or abnormal silence > 1.5s)      [FAIL]
4. layout_overflow_and_collision (check_frames zero overflow/collision/missing glyph) [FAIL]
5. whitelist_aware_freeze   (non-whitelisted freeze > 2.5s)                           [WARN]
6. dual_disclosure_and_license (ai_label_enabled, ffprobe metadata, --prod license)   [FAIL]
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.core.lock import ProcessTreeGuard
from backend.core.storage import sha256_file
from backend.schemas.common import ALLOWED_PROD_LICENSES
from backend.schemas.export import (
    LoudnormMeasurementSchema,
    QACheckResultSchema,
    QAReportArtifact,
)
from backend.schemas.render import RenderManifestArtifact
from backend.schemas.timeline import TimelineCompiledArtifact

AV_SYNC_MAX_DIFF_MS = 50.0
LOUDNESS_MIN_LUFS = -17.0
LOUDNESS_MAX_LUFS = -15.0
TRUE_PEAK_MAX_DBTP = -1.0
BLACK_FRAME_MAX_SEC = 0.20
SILENCE_MAX_SEC = 1.50
FREEZE_WARN_SEC = 2.50
FREEZE_WHITELIST_PRIMITIVES = frozenset({"evidence_doc", "editorial_card", "intentional_hold"})

_BLACK_RE = re.compile(
    r"black_start:(?P<start>[0-9.]+)\s+black_end:(?P<end>[0-9.]+)\s+black_duration:(?P<dur>[0-9.]+)"
)
_SILENCE_START_RE = re.compile(r"silence_start:\s*(?P<start>-?[0-9.]+)")
_SILENCE_END_RE = re.compile(
    r"silence_end:\s*(?P<end>-?[0-9.]+)\s*\|\s*silence_duration:\s*(?P<dur>[0-9.]+)"
)
_FREEZE_START_RE = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*(?P<start>[0-9.]+)")
_FREEZE_END_RE = re.compile(r"lavfi\.freezedetect\.freeze_end:\s*(?P<end>[0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"lavfi\.freezedetect\.freeze_duration:\s*(?P<dur>[0-9.]+)")


class QAProbeError(RuntimeError):
    """Raised when ffprobe or ffmpeg QA inspection cannot execute."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _run_guarded_cmd(
    cmd: Sequence[str],
    *,
    timeout: float = 120.0,
) -> Tuple[int, str, str]:
    """Run a read-only probe/filter command under ProcessTreeGuard without pipe deadlocks."""
    with ProcessTreeGuard(install_signal_handlers=False) as guard:
        proc = guard.spawn(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
        )
        out_b, err_b = proc.communicate(timeout=timeout)
        return (
            int(proc.returncode or 0),
            (out_b or b"").decode("utf-8", errors="replace"),
            (err_b or b"").decode("utf-8", errors="replace"),
        )


def check_mp4_faststart(mp4_path: Path) -> bool:
    """Inspect top-level ISO BMFF / MP4 atoms to verify `moov` appears before `mdat` (+faststart)."""
    moov_offset: Optional[int] = None
    mdat_offset: Optional[int] = None
    try:
        file_size = mp4_path.stat().st_size
        with open(mp4_path, "rb") as fh:
            pos = 0
            while pos + 8 <= file_size:
                fh.seek(pos)
                header = fh.read(8)
                if len(header) < 8:
                    break
                size, box_type = struct.unpack(">I4s", header)
                if size == 1:
                    ext = fh.read(8)
                    if len(ext) < 8:
                        break
                    size = struct.unpack(">Q", ext)[0]
                    if size < 16:
                        break
                elif size == 0:
                    size = file_size - pos
                elif size < 8:
                    break

                if box_type == b"moov" and moov_offset is None:
                    moov_offset = pos
                elif box_type == b"mdat" and mdat_offset is None:
                    mdat_offset = pos
                if moov_offset is not None and mdat_offset is not None:
                    break
                pos += size
    except OSError:
        return False

    return moov_offset is not None and (mdat_offset is None or moov_offset < mdat_offset)


def _parse_fps_fraction(rate_str: Optional[str]) -> Optional[float]:
    if not rate_str:
        return None
    s = str(rate_str).strip()
    if "/" in s:
        num_s, den_s = s.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            if num <= 0 or den <= 0 or not math.isfinite(num) or not math.isfinite(den):
                return None
            return num / den
        except ValueError:
            return None
    try:
        val = float(s)
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def probe_media_file(mp4_path: Path, *, ffprobe_bin: str = "ffprobe") -> Dict[str, Any]:
    """Run ffprobe JSON inspection on an MP4/audio file."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(mp4_path),
    ]
    rc, stdout, stderr = _run_guarded_cmd(cmd, timeout=60.0)
    if rc != 0:
        raise QAProbeError("FFPROBE_FAILED", f"ffprobe failed (rc={rc}): {stderr.strip()[:300]}")
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise QAProbeError("FFPROBE_INVALID_JSON", f"ffprobe returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise QAProbeError("FFPROBE_INVALID_JSON", "ffprobe root must be a JSON object.")
    return data


def parse_loudnorm_json_from_stderr(stderr_text: str) -> Optional[Dict[str, Any]]:
    """Extract the last JSON object printed by FFmpeg `loudnorm=...:print_format=json`."""
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _safe_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().lower()
    if s in ("", "-inf", "inf", "+inf", "nan", "n/a"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def measure_audio_loudnorm(
    media_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> LoudnormMeasurementSchema:
    """Measure EBU R128 loudness (I, TP, LRA, thresh, offset) on an audio/video file."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(media_path),
        "-vn",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        os.devnull,
    ]
    rc, _, stderr = _run_guarded_cmd(cmd, timeout=120.0)
    if rc != 0:
        raise QAProbeError("QA_LOUDNORM_MEASURE_FAILED", f"ffmpeg loudnorm measure failed: {stderr.strip()[:300]}")
    raw = parse_loudnorm_json_from_stderr(stderr)
    if raw is None:
        raise QAProbeError("QA_LOUDNORM_PARSE_FAILED", "Could not parse loudnorm JSON from ffmpeg stderr.")
    in_i = _safe_float_or_none(raw.get("input_i"))
    in_tp = _safe_float_or_none(raw.get("input_tp"))
    in_lra = _safe_float_or_none(raw.get("input_lra"))
    in_thresh = _safe_float_or_none(raw.get("input_thresh"))
    offset = _safe_float_or_none(raw.get("target_offset"))
    norm_type_raw = str(raw.get("normalization_type") or "linear").strip().lower()
    if in_i is None or in_i < -70.0:
        return LoudnormMeasurementSchema(
            input_i=in_i,
            input_tp=in_tp,
            input_lra=in_lra,
            input_thresh=in_thresh,
            target_offset=offset,
            output_i=in_i,
            output_tp=in_tp,
            normalization_type="silent_bypass",
        )
    norm_type = "dynamic" if norm_type_raw == "dynamic" else "linear"
    return LoudnormMeasurementSchema(
        input_i=in_i,
        input_tp=in_tp,
        input_lra=in_lra,
        input_thresh=in_thresh,
        target_offset=offset,
        output_i=in_i,
        output_tp=in_tp,
        normalization_type=norm_type,
    )


def detect_black_and_silence(
    mp4_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    black_min_sec: float = BLACK_FRAME_MAX_SEC,
    silence_min_sec: float = SILENCE_MAX_SEC,
    media_dur_s: Optional[float] = None,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    """Run FFmpeg blackdetect + silencedetect in one pass and parse intervals."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(mp4_path),
        "-vf",
        f"blackdetect=d={black_min_sec:.2f}:pix_th=0.10",
        "-af",
        f"silencedetect=n=-60dB:d={silence_min_sec:.2f}",
        "-f",
        "null",
        os.devnull,
    ]
    rc, _, stderr = _run_guarded_cmd(cmd, timeout=120.0)
    if rc != 0:
        raise QAProbeError("QA_DETECT_FAILED", f"black/silence detect failed: {stderr.strip()[:300]}")

    blacks: List[Dict[str, float]] = []
    for m in _BLACK_RE.finditer(stderr):
        blacks.append(
            {
                "start_s": float(m.group("start")),
                "end_s": float(m.group("end")),
                "duration_s": float(m.group("dur")),
            }
        )

    silences: List[Dict[str, float]] = []
    pending_start: Optional[float] = None
    for line in stderr.splitlines():
        ms = _SILENCE_START_RE.search(line)
        if ms:
            pending_start = max(0.0, float(ms.group("start")))
        me = _SILENCE_END_RE.search(line)
        if me:
            end_s = float(me.group("end"))
            dur_s = float(me.group("dur"))
            start_s = pending_start if pending_start is not None else max(0.0, end_s - dur_s)
            silences.append({"start_s": start_s, "end_s": end_s, "duration_s": dur_s})
            pending_start = None
    if pending_start is not None:
        end_s = media_dur_s if (media_dur_s is not None and media_dur_s >= pending_start) else None
        if end_s is None:
            try:
                p_info = probe_media_file(mp4_path)
                end_s = _safe_float_or_none((p_info.get("format") or {}).get("duration"))
            except Exception:
                end_s = None
        if end_s is not None and end_s >= pending_start:
            dur_s = max(0.0, end_s - pending_start)
            if dur_s >= silence_min_sec - 1e-6:
                silences.append({"start_s": pending_start, "end_s": end_s, "duration_s": dur_s})
    return blacks, silences


def detect_audio_silence(
    audio_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    silence_min_sec: float = SILENCE_MAX_SEC,
    media_dur_s: Optional[float] = None,
) -> List[Dict[str, float]]:
    """Run FFmpeg silencedetect on a pure-speech WAV track (before BGM/SFX) with EOF flush."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-vn",
        "-af",
        f"silencedetect=n=-60dB:d={silence_min_sec:.2f}",
        "-f",
        "null",
        os.devnull,
    ]
    rc, _, stderr = _run_guarded_cmd(cmd, timeout=120.0)
    if rc != 0:
        raise QAProbeError("QA_DETECT_FAILED", f"speech silencedetect failed: {stderr.strip()[:300]}")

    silences: List[Dict[str, float]] = []
    pending_start: Optional[float] = None
    for line in stderr.splitlines():
        ms = _SILENCE_START_RE.search(line)
        if ms:
            pending_start = max(0.0, float(ms.group("start")))
        me = _SILENCE_END_RE.search(line)
        if me:
            end_s = float(me.group("end"))
            dur_s = float(me.group("dur"))
            start_s = pending_start if pending_start is not None else max(0.0, end_s - dur_s)
            silences.append({"start_s": start_s, "end_s": end_s, "duration_s": dur_s})
            pending_start = None
    if pending_start is not None:
        end_s = media_dur_s if (media_dur_s is not None and media_dur_s >= pending_start) else None
        if end_s is None:
            try:
                p_info = probe_media_file(audio_path)
                end_s = _safe_float_or_none((p_info.get("format") or {}).get("duration"))
            except Exception:
                end_s = None
        if end_s is not None and end_s >= pending_start:
            dur_s = max(0.0, end_s - pending_start)
            if dur_s >= silence_min_sec - 1e-6:
                silences.append({"start_s": pending_start, "end_s": end_s, "duration_s": dur_s})
    return silences


def detect_freeze_intervals(
    mp4_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    freeze_min_sec: float = FREEZE_WARN_SEC,
    video_dur_s: Optional[float] = None,
) -> List[Dict[str, float]]:
    """Run FFmpeg freezedetect and parse freeze intervals."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(mp4_path),
        "-an",
        "-vf",
        f"freezedetect=n=0.003:d={freeze_min_sec:.2f}",
        "-f",
        "null",
        os.devnull,
    ]
    rc, _, stderr = _run_guarded_cmd(cmd, timeout=120.0)
    if rc != 0:
        raise QAProbeError("QA_FREEZE_DETECT_FAILED", f"freezedetect failed: {stderr.strip()[:300]}")

    freezes: List[Dict[str, float]] = []
    cur_start: Optional[float] = None
    cur_dur: Optional[float] = None
    for line in stderr.splitlines():
        ms = _FREEZE_START_RE.search(line)
        if ms:
            cur_start = float(ms.group("start"))
            cur_dur = None
        md = _FREEZE_DUR_RE.search(line)
        if md:
            cur_dur = float(md.group("dur"))
        me = _FREEZE_END_RE.search(line)
        if me:
            end_s = float(me.group("end"))
            start_s = cur_start if cur_start is not None else max(0.0, end_s - (cur_dur or 0.0))
            dur_s = cur_dur if cur_dur is not None else max(0.0, end_s - start_s)
            freezes.append({"start_s": start_s, "end_s": end_s, "duration_s": dur_s})
            cur_start = None
            cur_dur = None
    if cur_start is not None:
        end_s = video_dur_s if (video_dur_s is not None and video_dur_s >= cur_start) else None
        if end_s is None:
            try:
                p_info = probe_media_file(mp4_path)
                end_s = _safe_float_or_none((p_info.get("format") or {}).get("duration"))
            except Exception:
                end_s = None
        if end_s is not None and end_s >= cur_start:
            dur_s = cur_dur if cur_dur is not None else max(0.0, end_s - cur_start)
            if dur_s >= freeze_min_sec - 1e-6:
                freezes.append({"start_s": cur_start, "end_s": end_s, "duration_s": dur_s})
    return freezes


EXPECTED_DUR_MAX_DIFF_MS = 100.0


def _check_1_av_sync_and_encoding(
    probe: Dict[str, Any],
    *,
    mp4_path: Path,
    expected_fps: int,
    expected_total_dur_ms: Optional[int] = None,
) -> QACheckResultSchema:
    streams = probe.get("streams") or []
    v_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"), None)
    fmt = probe.get("format") or {}

    reasons: List[str] = []
    if v_stream is None:
        reasons.append("missing video stream")
    if a_stream is None:
        reasons.append("missing audio stream")

    fmt_dur_s = _safe_float_or_none(fmt.get("duration"))
    v_dur_s = _safe_float_or_none(v_stream.get("duration")) if v_stream else None
    a_dur_s = _safe_float_or_none(a_stream.get("duration")) if a_stream else None
    if v_dur_s is None:
        v_dur_s = fmt_dur_s
    if a_dur_s is None:
        a_dur_s = fmt_dur_s

    diff_ms: Optional[float] = None
    if v_dur_s is None or a_dur_s is None:
        reasons.append("unable to determine video/audio duration")
    else:
        diff_ms = abs(v_dur_s - a_dur_s) * 1000.0
        if round(diff_ms, 3) >= AV_SYNC_MAX_DIFF_MS:
            reasons.append(f"|video_dur - audio_dur|={diff_ms:.1f}ms >= {AV_SYNC_MAX_DIFF_MS:.0f}ms")
        if expected_total_dur_ms is not None:
            v_exp_diff_ms = abs(v_dur_s * 1000.0 - float(expected_total_dur_ms))
            a_exp_diff_ms = abs(a_dur_s * 1000.0 - float(expected_total_dur_ms))
            if round(v_exp_diff_ms, 3) >= EXPECTED_DUR_MAX_DIFF_MS:
                reasons.append(
                    f"|video_dur - expected_total_dur|={v_exp_diff_ms:.1f}ms >= {EXPECTED_DUR_MAX_DIFF_MS:.0f}ms "
                    f"(video={v_dur_s * 1000.0:.1f}ms, expected={expected_total_dur_ms}ms)"
                )
            if round(a_exp_diff_ms, 3) >= EXPECTED_DUR_MAX_DIFF_MS:
                reasons.append(
                    f"|audio_dur - expected_total_dur|={a_exp_diff_ms:.1f}ms >= {EXPECTED_DUR_MAX_DIFF_MS:.0f}ms "
                    f"(audio={a_dur_s * 1000.0:.1f}ms, expected={expected_total_dur_ms}ms)"
                )

    pix_fmt = str(v_stream.get("pix_fmt") or "") if v_stream else ""
    if pix_fmt != "yuv420p":
        reasons.append(f"pix_fmt={pix_fmt!r} != 'yuv420p'")

    r_fps = _parse_fps_fraction(v_stream.get("r_frame_rate")) if v_stream else None
    avg_fps = _parse_fps_fraction(v_stream.get("avg_frame_rate")) if v_stream else None
    is_cfr = (
        r_fps is not None
        and avg_fps is not None
        and abs(r_fps - avg_fps) <= 0.15
        and abs(avg_fps - float(expected_fps)) <= 0.25
    )
    if not is_cfr:
        reasons.append(f"non-CFR or fps mismatch (r={r_fps}, avg={avg_fps}, expected={expected_fps})")

    audio_sample_rate_hz: Optional[int] = None
    if a_stream is not None:
        sr_raw = a_stream.get("sample_rate")
        if isinstance(sr_raw, bool) or sr_raw is None:
            audio_sample_rate_hz = None
        else:
            try:
                audio_sample_rate_hz = int(sr_raw)
            except (TypeError, ValueError):
                audio_sample_rate_hz = None
        if audio_sample_rate_hz != 48000:
            reasons.append(f"audio sample_rate={sr_raw!r} != 48000Hz")

    faststart_ok = check_mp4_faststart(mp4_path)
    if not faststart_ok:
        reasons.append("moov atom not before mdat (+faststart missing)")

    status = "PASS" if not reasons else "FAIL"
    summary = (
        f"AV sync {diff_ms:.1f}ms, yuv420p, CFR {avg_fps:.2f}fps, +faststart OK"
        if status == "PASS" and diff_ms is not None and avg_fps is not None
        else "; ".join(reasons)
    )
    return QACheckResultSchema(
        check_id=1,
        name="av_sync_and_encoding",
        status=status,
        severity_on_fail="FAIL",
        summary=summary,
        metrics={
            "video_dur_ms": round(v_dur_s * 1000.0, 2) if v_dur_s is not None else None,
            "audio_dur_ms": round(a_dur_s * 1000.0, 2) if a_dur_s is not None else None,
            "expected_total_dur_ms": expected_total_dur_ms,
            "av_diff_ms": round(diff_ms, 2) if diff_ms is not None else None,
            "pix_fmt": pix_fmt,
            "r_fps": round(r_fps, 4) if r_fps is not None else None,
            "avg_fps": round(avg_fps, 4) if avg_fps is not None else None,
            "cfr": is_cfr,
            "audio_sample_rate_hz": audio_sample_rate_hz,
            "faststart": faststart_ok,
        },
    )


def _check_2_master_loudness(
    measured: LoudnormMeasurementSchema,
    *,
    mix_loudnorm: Optional[LoudnormMeasurementSchema] = None,
) -> QACheckResultSchema:
    norm_type = (
        mix_loudnorm.normalization_type
        if mix_loudnorm is not None
        else measured.normalization_type
    )
    out_i = measured.output_i
    out_tp = measured.output_tp
    reasons: List[str] = []

    if out_i is None or out_tp is None:
        reasons.append("silent or unmeasurable master audio (-inf LUFS)")
    else:
        if not (LOUDNESS_MIN_LUFS <= out_i <= LOUDNESS_MAX_LUFS):
            reasons.append(f"I={out_i:.2f} LUFS outside [{LOUDNESS_MIN_LUFS}, {LOUDNESS_MAX_LUFS}]")
        if out_tp >= TRUE_PEAK_MAX_DBTP:
            reasons.append(f"TP={out_tp:.2f} dBTP >= {TRUE_PEAK_MAX_DBTP:.1f} dBTP")

    if reasons:
        status = "FAIL"
        summary = "; ".join(reasons)
    elif norm_type == "dynamic":
        status = "WARN"
        summary = f"Loudness in range (I={out_i:.2f} LUFS, TP={out_tp:.2f} dBTP) but loudnorm fell back to dynamic mode"
    else:
        status = "PASS"
        summary = f"Master loudness OK: I={out_i:.2f} LUFS, TP={out_tp:.2f} dBTP ({norm_type})"

    return QACheckResultSchema(
        check_id=2,
        name="master_loudness_and_peak",
        status=status,
        severity_on_fail="FAIL",
        summary=summary,
        metrics={
            "measured_i_lufs": out_i,
            "measured_tp_dbtp": out_tp,
            "normalization_type": norm_type,
        },
    )


def _check_3_black_and_silence(
    blacks: Sequence[Dict[str, float]],
    silences: Sequence[Dict[str, float]],
    *,
    speech_silences: Sequence[Dict[str, float]] = (),
    silent_chapters: Sequence[str] = (),
) -> QACheckResultSchema:
    bad_blacks = [b for b in blacks if b["duration_s"] > BLACK_FRAME_MAX_SEC]
    bad_silences = [s for s in silences if s["duration_s"] > SILENCE_MAX_SEC]
    bad_speech_silences = [s for s in speech_silences if s["duration_s"] > SILENCE_MAX_SEC]
    reasons: List[str] = []
    if bad_blacks:
        reasons.append(f"{len(bad_blacks)} black interval(s) > {int(BLACK_FRAME_MAX_SEC * 1000)}ms")
    if bad_silences:
        reasons.append(f"{len(bad_silences)} silence interval(s) > {SILENCE_MAX_SEC:.1f}s")
    if bad_speech_silences:
        reasons.append(
            f"{len(bad_speech_silences)} pre-BGM speech silence interval(s) > {SILENCE_MAX_SEC:.1f}s"
        )
    if silent_chapters:
        reasons.append(f"silent speech chapter(s) detected: {list(silent_chapters)}")

    status = "PASS" if not reasons else "FAIL"
    return QACheckResultSchema(
        check_id=3,
        name="black_frame_and_silence",
        status=status,
        severity_on_fail="FAIL",
        summary="Zero unplanned black frames (>200ms) and zero abnormal silences (>1.5s)"
        if status == "PASS"
        else "; ".join(reasons),
        metrics={
            "black_intervals": list(bad_blacks),
            "silence_intervals": list(bad_silences),
            "speech_silence_intervals": list(bad_speech_silences),
            "silent_chapters": list(silent_chapters),
        },
    )


def _check_4_layout_overflow_and_collision(
    render_manifest: RenderManifestArtifact,
) -> QACheckResultSchema:
    failures: List[str] = []
    total_beats = 0
    total_checks = 0
    for ch in render_manifest.chapters:
        for beat in ch.beats:
            total_beats += 1
            if beat.check_frames and not beat.layout_checks:
                failures.append(f"{ch.chapter_id}/{beat.beat_id}: missing layout_checks")
                continue
            for chk in beat.layout_checks:
                total_checks += 1
                if (
                    not chk.ok
                    or chk.overflow_x_px > 0.0
                    or chk.overflow_y_px > 0.0
                    or chk.safe_zone_collision
                    or chk.ai_badge_collision
                    or not chk.fonts_ready
                    or chk.missing_glyphs
                ):
                    failures.append(
                        f"{ch.chapter_id}/{beat.beat_id}@f{chk.frame_index}: "
                        f"{', '.join(chk.reasons) or 'layout_check_failed'}"
                    )

    status = "PASS" if not failures else "FAIL"
    return QACheckResultSchema(
        check_id=4,
        name="layout_overflow_and_collision",
        status=status,
        severity_on_fail="FAIL",
        summary=f"All {total_checks} check_frames across {total_beats} beats passed with zero overflow/collision/missing glyphs"
        if status == "PASS"
        else f"{len(failures)} layout check failure(s): {failures[0]}",
        metrics={
            "total_beats": total_beats,
            "total_frame_checks": total_checks,
            "failures": failures[:20],
        },
    )


def _check_5_whitelist_aware_freeze(
    freezes: Sequence[Dict[str, float]],
    *,
    render_manifest: RenderManifestArtifact,
    timeline_artifact: TimelineCompiledArtifact,
) -> QACheckResultSchema:
    # Build global beat windows [(start_s, end_s, primitive, chapter_id, beat_id)]
    prim_by_key: Dict[Tuple[str, str], str] = {}
    for ch in render_manifest.chapters:
        for b in ch.beats:
            prim_by_key[(ch.chapter_id, b.beat_id)] = b.primitive

    beat_windows: List[Tuple[float, float, str, str, str]] = []
    offset_s = 0.0
    for tl_ch in timeline_artifact.chapters:
        for tl_b in tl_ch.beats:
            b_start = offset_s + tl_b.slot_start_ms / 1000.0
            b_end = offset_s + tl_b.slot_end_ms / 1000.0
            prim = prim_by_key.get((tl_ch.chapter_id, tl_b.beat_id), "unknown")
            beat_windows.append((b_start, b_end, prim, tl_ch.chapter_id, tl_b.beat_id))
        offset_s += tl_ch.chapter_slot_dur_ms / 1000.0

    flagged: List[Dict[str, Any]] = []
    for frz in freezes:
        if frz["duration_s"] <= FREEZE_WARN_SEC:
            continue
        f_start, f_end = frz["start_s"], frz["end_s"]
        non_wl_dur_s = 0.0
        overlapping_non_wl: List[str] = []
        for b_start, b_end, prim, ch_id, b_id in beat_windows:
            ov = min(f_end, b_end) - max(f_start, b_start)
            if ov > 0.0 and prim not in FREEZE_WHITELIST_PRIMITIVES:
                non_wl_dur_s += ov
                overlapping_non_wl.append(f"{ch_id}/{b_id}({prim})")
        if overlapping_non_wl and round(non_wl_dur_s, 3) > FREEZE_WARN_SEC:
            flagged.append(
                {
                    "start_s": f_start,
                    "end_s": f_end,
                    "duration_s": frz["duration_s"],
                    "non_whitelisted_duration_s": round(non_wl_dur_s, 3),
                    "beats": overlapping_non_wl,
                }
            )

    status = "WARN" if flagged else "PASS"
    return QACheckResultSchema(
        check_id=5,
        name="whitelist_aware_freeze",
        status=status,
        severity_on_fail="WARN",
        summary="No non-whitelisted static freeze > 2.5s detected"
        if status == "PASS"
        else f"{len(flagged)} non-whitelisted freeze interval(s) > 2.5s detected",
        metrics={
            "total_freezes_detected": len(freezes),
            "flagged_non_whitelist_freezes": flagged[:20],
        },
    )


def _check_6_dual_disclosure_and_license(
    probe: Dict[str, Any],
    *,
    render_manifest: RenderManifestArtifact,
    asset_manifest: Dict[str, Dict[str, Any]],
    prod: bool,
) -> QACheckResultSchema:
    reasons: List[str] = []
    if not render_manifest.ai_label_enabled:
        reasons.append("render_manifest.ai_label_enabled is False")

    fmt = probe.get("format") or {}
    tags = fmt.get("tags") or {}
    tag_map = {str(k).lower(): str(v) for k, v in tags.items()} if isinstance(tags, dict) else {}
    comment = tag_map.get("comment", "")
    description = tag_map.get("description", "")
    encoder = tag_map.get("encoder", "")
    has_meta = any(
        ("ai-assisted" in v.lower() or "knowflow" in v.lower())
        for v in (comment, description, encoder)
    )
    if not has_meta:
        reasons.append("ffprobe MP4 container metadata missing KnowFlow AI disclosure tag")

    unknown_assets: List[str] = []
    missing_sha_assets: List[str] = []
    for aid, entry in asset_manifest.items():
        lic = str(entry.get("license") or "").strip().lower()
        if lic not in ALLOWED_PROD_LICENSES:
            unknown_assets.append(f"{aid}({lic or '<missing>'})")
        if prod and not str(entry.get("sha256") or "").strip():
            missing_sha_assets.append(aid)

    media_stage_beats = [
        (ch.chapter_id, b.beat_id, b.media_asset_id)
        for ch in render_manifest.chapters
        for b in ch.beats
        if b.primitive == "media_stage"
    ]
    missing_media_assets: List[str] = []
    if prod and media_stage_beats:
        if not asset_manifest:
            reasons.append(
                f"media_stage beat(s) present under --prod ({len(media_stage_beats)}) "
                "but asset_manifest.json is missing or empty"
            )
        else:
            for ch_id, b_id, aid in media_stage_beats:
                if not aid or not str(aid).strip() or str(aid) not in asset_manifest:
                    missing_media_assets.append(f"{ch_id}/{b_id}:{aid or '<missing>'}")
            if missing_media_assets:
                reasons.append(
                    f"media_stage asset_id(s) missing from asset_manifest.json in --prod: {missing_media_assets}"
                )

    if prod and unknown_assets:
        reasons.append(f"unknown/missing license in --prod: {unknown_assets}")
    if prod and missing_sha_assets:
        reasons.append(f"missing sha256 in --prod: {missing_sha_assets}")

    status = "PASS" if not reasons else "FAIL"
    return QACheckResultSchema(
        check_id=6,
        name="dual_disclosure_and_license",
        status=status,
        severity_on_fail="FAIL",
        summary="Dual AI disclosure (visual badge + MP4 metadata) and license gate passed"
        if status == "PASS"
        else "; ".join(reasons),
        metrics={
            "ai_label_enabled": render_manifest.ai_label_enabled,
            "metadata_comment": comment,
            "metadata_encoder": encoder,
            "unknown_license_assets": unknown_assets,
            "missing_sha256_assets": missing_sha_assets,
        },
    )


def run_six_item_qa(
    *,
    final_mp4_path: Path,
    project_dir: Path,
    render_manifest: RenderManifestArtifact,
    timeline_artifact: TimelineCompiledArtifact,
    asset_manifest: Dict[str, Dict[str, Any]],
    prod: bool,
    mix_loudnorm: Optional[LoudnormMeasurementSchema] = None,
    speech_only_wav: Optional[Path] = None,
    silent_chapters: Sequence[str] = (),
    reported_video_path: Optional[str] = None,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> Tuple[QAReportArtifact, Dict[str, Any], LoudnormMeasurementSchema]:
    """Execute all 6 named mastering QA checks against `final.mp4` and return `(report, probe, measured_loudnorm)`."""
    probe = probe_media_file(final_mp4_path, ffprobe_bin=ffprobe_bin)
    measured_ln = measure_audio_loudnorm(final_mp4_path, ffmpeg_bin=ffmpeg_bin)
    fmt_dur_s = _safe_float_or_none((probe.get("format") or {}).get("duration"))
    blacks, silences = detect_black_and_silence(
        final_mp4_path, ffmpeg_bin=ffmpeg_bin, media_dur_s=fmt_dur_s
    )
    speech_silences: List[Dict[str, float]] = []
    if speech_only_wav is not None and speech_only_wav.is_file():
        speech_silences = detect_audio_silence(
            speech_only_wav, ffmpeg_bin=ffmpeg_bin, media_dur_s=fmt_dur_s
        )
    freezes = detect_freeze_intervals(
        final_mp4_path, ffmpeg_bin=ffmpeg_bin, video_dur_s=fmt_dur_s
    )

    checks = [
        _check_1_av_sync_and_encoding(
            probe,
            mp4_path=final_mp4_path,
            expected_fps=render_manifest.fps,
            expected_total_dur_ms=sum(c.chapter_slot_dur_ms for c in timeline_artifact.chapters),
        ),
        _check_2_master_loudness(measured_ln, mix_loudnorm=mix_loudnorm),
        _check_3_black_and_silence(
            blacks,
            silences,
            speech_silences=speech_silences,
            silent_chapters=silent_chapters,
        ),
        _check_4_layout_overflow_and_collision(render_manifest),
        _check_5_whitelist_aware_freeze(
            freezes,
            render_manifest=render_manifest,
            timeline_artifact=timeline_artifact,
        ),
        _check_6_dual_disclosure_and_license(
            probe,
            render_manifest=render_manifest,
            asset_manifest=asset_manifest,
            prod=prod,
        ),
    ]

    warnings = [f"QA#{c.check_id} ({c.name}): {c.summary}" for c in checks if c.status == "WARN"]
    passed = all(c.status != "FAIL" for c in checks)

    if reported_video_path is not None:
        rel_video = reported_video_path
    else:
        try:
            rel_video = final_mp4_path.relative_to(project_dir).as_posix()
        except ValueError:
            rel_video = final_mp4_path.name

    report = QAReportArtifact(
        job_id=render_manifest.job_id,
        prod_mode=prod,
        passed=passed,
        video_path=rel_video,
        video_sha256=sha256_file(final_mp4_path),
        checks=checks,
        warnings=warnings,
    )
    return report, probe, measured_ln
