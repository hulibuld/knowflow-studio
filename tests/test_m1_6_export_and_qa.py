"""M1-6 tests: Stage 6b master audio mix, fontsdir hardsub burn-in, cross-platform MP4 & 6-item QA."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Tuple
from unittest import mock

from backend.cli.main import main as cli_main
from backend.core.storage import canonical_json_hash, sha256_file
from backend.qa.checks import (
    _check_3_black_and_silence,
    _check_4_layout_overflow_and_collision,
    _check_5_whitelist_aware_freeze,
    _check_6_dual_disclosure_and_license,
    check_mp4_faststart,
)
from backend.schemas.render import (
    BeatRenderRecordSchema,
    ChapterRenderArtifactSchema,
    FrameLayoutCheckSchema,
    RenderManifestArtifact,
)
from backend.schemas.subtitle_style import SubtitleStyleConfig
from backend.schemas.timeline import (
    BeatTimelineSlotSchema,
    ChapterTimelineSchema,
    TimelineCompiledArtifact,
)
from backend.providers.tts.base import PronStrategy
from backend.stages.s4_voice import AudioQCResult, ChapterVoiceArtifact, VoiceManifestArtifact
from backend.stages.s6_edit_qa_export import (
    ExportStageError,
    SfxEvent,
    check_ffmpeg_has_libass,
    export_final_file,
    export_final_stage,
)


def _write_tone_wav(
    path: Path,
    *,
    duration_s: float,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
    sample_rate: int = 48000,
) -> None:
    """Write a deterministic 16-bit PCM mono WAV (non-silent speech-like modulated tone)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * sample_rate))
    frames = bytearray()
    for i in range(n_samples):
        t = i / sample_rate
        # Gentle AM modulation so it is neither flat silence nor harsh clipping
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 3.0 * t)
        val = amplitude * env * math.sin(2.0 * math.pi * freq_hz * t)
        sample = max(-32767, min(32767, int(round(val * 32767))))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _write_silent_wav(path: Path, *, duration_s: float, sample_rate: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)


def _write_test_mp4(
    path: Path,
    *,
    duration_s: float,
    fps: int = 30,
    width: int = 640,
    height: int = 360,
    color_mode: str = "testsrc2",
) -> None:
    """Generate a real CFR yuv420p MP4 using FFmpeg lavfi (`testsrc2` moves every frame -> no black/freeze)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    src = f"{color_mode}=size={width}x{height}:rate={fps}:duration={duration_s:.3f}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        src,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-movflags",
        "+faststart",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg test mp4 failed: {res.stderr}")


def _write_sample_ass_srt(proj: Path) -> None:
    sub_dir = proj / "subtitles"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ass_text = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 640\n"
        "PlayResY: 360\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Noto Sans CJK SC,24,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,24,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.10,0:00:02.00,Default,,0,0,0,,测试字幕第一句\n"
        "Dialogue: 0,0:00:02.50,0:00:04.20,Default,,0,0,0,,测试字幕第二句\n"
    )
    srt_text = "1\n00:00:00,100 --> 00:00:02,000\n测试字幕第一句\n\n2\n00:00:02,500 --> 00:00:04,200\n测试字幕第二句\n"
    (sub_dir / "full.ass").write_text(ass_text, encoding="utf-8")
    (sub_dir / "full.srt").write_text(srt_text, encoding="utf-8")


def _make_two_chapter_export_project(
    proj: Path,
    *,
    silent_audio: bool = False,
    prod_compatible: bool = False,
) -> Tuple[Path, Path, Path]:
    """Create a complete 2-chapter project with real MP4s (ch01=2.5s incl 0.5s tail, ch02=2.0s) and WAVs."""
    job_id = "job_m1_6_test"
    fps = 30
    w, h = 640, 360

    ch01_mp4 = proj / "renders" / "ch01.mp4"
    ch02_mp4 = proj / "renders" / "ch02.mp4"
    _write_test_mp4(ch01_mp4, duration_s=2.5, fps=fps, width=w, height=h)
    _write_test_mp4(ch02_mp4, duration_s=2.0, fps=fps, width=w, height=h)

    ch01_wav = proj / "audio" / "ch01.wav"
    ch02_wav = proj / "audio" / "ch02.wav"
    if silent_audio:
        _write_silent_wav(ch01_wav, duration_s=2.0)
        _write_silent_wav(ch02_wav, duration_s=2.0)
    else:
        _write_tone_wav(ch01_wav, duration_s=2.0, freq_hz=440.0)
        _write_tone_wav(ch02_wav, duration_s=2.0, freq_hz=523.25)

    _write_sample_ass_srt(proj)

    tl_art = TimelineCompiledArtifact(
        job_id=job_id,
        fps=fps,
        aligner_backend="qwen3_forced_aligner" if prod_compatible else "synthetic_dev",
        dev_only=not prod_compatible,
        chapters=[
            ChapterTimelineSchema(
                chapter_id="ch01",
                fps=fps,
                chapter_audio_dur_ms=2000,
                chapter_slot_dur_ms=2500,
                breathing_tail_ms=500,
                breathing_tail_frames=15,
                lcs_match_ratio=0.99,
                interpolated_ratio=0.01,
                alignment_degraded=False,
                beats=[
                    BeatTimelineSlotSchema(
                        beat_id="b01",
                        min_start_ms=0,
                        max_end_ms=2000,
                        slot_start_ms=0,
                        slot_end_ms=2500,
                        slot_dur_ms=2500,
                        start_frame=0,
                        end_frame=75,
                        frame_count=75,
                        breathing_tail_ms=500,
                        breathing_tail_frames=15,
                        max_subtitle_lines=1,
                    )
                ],
                warnings=[] if prod_compatible else ["DEV_SYNTHETIC_ALIGNER_USED: dev-only"],
            ),
            ChapterTimelineSchema(
                chapter_id="ch02",
                fps=fps,
                chapter_audio_dur_ms=2000,
                chapter_slot_dur_ms=2000,
                breathing_tail_ms=0,
                breathing_tail_frames=0,
                lcs_match_ratio=0.99,
                interpolated_ratio=0.0,
                alignment_degraded=False,
                beats=[
                    BeatTimelineSlotSchema(
                        beat_id="b01",
                        min_start_ms=0,
                        max_end_ms=2000,
                        slot_start_ms=0,
                        slot_end_ms=2000,
                        slot_dur_ms=2000,
                        start_frame=0,
                        end_frame=60,
                        frame_count=60,
                        breathing_tail_ms=0,
                        breathing_tail_frames=0,
                        max_subtitle_lines=1,
                    )
                ],
                warnings=[],
            ),
        ],
    )

    qc_stub = AudioQCResult(
        duration_ms=2000,
        sample_rate_hz=48000,
        channels=1,
        peak_dbfs=-3.5,
        input_i_lufs=-18.0,
        input_tp_dbtp=-3.0,
        measured_i_lufs=-18.0,
        measured_tp_dbtp=-3.0,
    )
    vc_art = VoiceManifestArtifact(
        job_id=job_id,
        script_source_sha256=canonical_json_hash({"script": job_id}),
        provider="fish_audio" if prod_compatible else "edge_tts",
        prod_mode=prod_compatible,
        total_duration_ms=4000,
        chapters=[
            ChapterVoiceArtifact(
                chapter_id="ch01",
                audio_hash=canonical_json_hash({"ch": "ch01"}),
                provider="fish_audio" if prod_compatible else "edge_tts",
                model="fish-s1" if prod_compatible else "zh-CN-XiaoxiaoNeural",
                pron_strategy='phoneme',
                voice_fingerprint=canonical_json_hash({"voice": "v_test"}),
                wav_path="audio/ch01.wav",
                wav_sha256=sha256_file(ch01_wav),
                duration_ms=2000,
                qc=qc_stub,
            ),
            ChapterVoiceArtifact(
                chapter_id="ch02",
                audio_hash=canonical_json_hash({"ch": "ch02"}),
                provider="fish_audio" if prod_compatible else "edge_tts",
                model="fish-s1" if prod_compatible else "zh-CN-XiaoxiaoNeural",
                pron_strategy='phoneme',
                voice_fingerprint=canonical_json_hash({"voice": "v_test"}),
                wav_path="audio/ch02.wav",
                wav_sha256=sha256_file(ch02_wav),
                duration_ms=2000,
                qc=qc_stub,
            ),
        ],
    )

    rm_art = RenderManifestArtifact(
        job_id=job_id,
        render_stack="playwright-cdp" if prod_compatible else "stub_dev",
        prod_mode=prod_compatible,
        fps=fps,
        width=w,
        height=h,
        scale=1.0,
        ai_label_enabled=True,
        ai_badge_box_px={"x": 500, "y": 16, "width": 120, "height": 28},
        subtitle_style_sha256=canonical_json_hash({"style": "default"}),
        chapters=[
            ChapterRenderArtifactSchema(
                chapter_id="ch01",
                visual_hash=canonical_json_hash({"v": "ch01"}),
                backend="playwright-cdp" if prod_compatible else "stub_dev",
                        fps=fps,
                width=w,
                height=h,
                frame_count=75,
                duration_ms=2500,
                video_path="renders/ch01.mp4",
                video_sha256=sha256_file(ch01_mp4),
                beats=[
                    BeatRenderRecordSchema(
                        chapter_id="ch01",
                        beat_id="b01",
                        primitive="editorial_card",
                        start_frame=0,
                        end_frame=75,
                        frame_count=75,
                        breathing_tail_frames=15,
                        max_subtitle_lines=1,
                        safe_zone_bottom_px=72,
                        check_frames=[0, 37, 74],
                        layout_checks=[
                            FrameLayoutCheckSchema(frame_index=0, ok=True),
                            FrameLayoutCheckSchema(frame_index=37, ok=True),
                            FrameLayoutCheckSchema(frame_index=74, ok=True),
                        ],
                    )
                ],
            ),
            ChapterRenderArtifactSchema(
                chapter_id="ch02",
                visual_hash=canonical_json_hash({"v": "ch02"}),
                backend="playwright-cdp" if prod_compatible else "stub_dev",
                        fps=fps,
                width=w,
                height=h,
                frame_count=60,
                duration_ms=2000,
                video_path="renders/ch02.mp4",
                video_sha256=sha256_file(ch02_mp4),
                beats=[
                    BeatRenderRecordSchema(
                        chapter_id="ch02",
                        beat_id="b01",
                        primitive="data_chart",
                        start_frame=0,
                        end_frame=60,
                        frame_count=60,
                        breathing_tail_frames=0,
                        max_subtitle_lines=1,
                        safe_zone_bottom_px=72,
                        check_frames=[0, 30, 59],
                        layout_checks=[
                            FrameLayoutCheckSchema(frame_index=0, ok=True),
                            FrameLayoutCheckSchema(frame_index=30, ok=True),
                            FrameLayoutCheckSchema(frame_index=59, ok=True),
                        ],
                    )
                ],
            ),
        ],
    )

    rm_path = proj / "06_render_manifest.json"
    tl_path = proj / "05_timeline_compiled.json"
    vc_path = proj / "04_voice_manifest.json"
    rm_path.write_text(rm_art.model_dump_json(indent=2), encoding="utf-8")
    tl_path.write_text(tl_art.model_dump_json(indent=2), encoding="utf-8")
    vc_path.write_text(vc_art.model_dump_json(indent=2), encoding="utf-8")
    return rm_path, tl_path, vc_path


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
class TestM16ExportAndQA(unittest.TestCase):
    def test_01_faststart_box_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_fast = Path(tmp) / "fast.mp4"
            p_slow = Path(tmp) / "slow.mp4"
            # ftyp(16) + moov(16) + mdat(16)
            p_fast.write_bytes(
                struct.pack(">I4s", 16, b"ftyp") + b"\x00" * 8
                + struct.pack(">I4s", 16, b"moov") + b"\x00" * 8
                + struct.pack(">I4s", 16, b"mdat") + b"\x00" * 8
            )
            # ftyp(16) + mdat(16) + moov(16)
            p_slow.write_bytes(
                struct.pack(">I4s", 16, b"ftyp") + b"\x00" * 8
                + struct.pack(">I4s", 16, b"mdat") + b"\x00" * 8
                + struct.pack(">I4s", 16, b"moov") + b"\x00" * 8
            )
            self.assertTrue(check_mp4_faststart(p_fast))
            self.assertFalse(check_mp4_faststart(p_slow))

    def test_02_end_to_end_export_no_hardsub_and_six_item_qa_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            manifest, qa = export_final_file(
                rm_p,
                timeline_compiled_path=tl_p,
                voice_manifest_path=vc_p,
                hardsub=False,
                prod=True,
            )
            self.assertTrue(qa.passed, f"Expected all 6 QA checks to pass: {qa.model_dump_json(indent=2)}")
            self.assertEqual(len(qa.checks), 6)
            self.assertTrue((proj / "final.mp4").is_file())
            self.assertTrue((proj / "captions.ass").is_file())
            self.assertTrue((proj / "captions.srt").is_file())
            self.assertTrue((proj / "qa_report.json").is_file())
            self.assertTrue((proj / "06_export_manifest.json").is_file())
            self.assertTrue(check_mp4_faststart(proj / "final.mp4"))
            # Verify 0ms shrinkage across 2.5s + 2.0s = 4500ms within 50ms tolerance
            self.assertLess(abs(manifest.video_duration_ms - 4500), 60)
            self.assertLess(abs(manifest.video_duration_ms - manifest.audio_duration_ms), 50)

    def test_03_hardsub_libass_live_or_fail_fast_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            if check_ffmpeg_has_libass():
                manifest, qa = export_final_file(
                    rm_p,
                    timeline_compiled_path=tl_p,
                    voice_manifest_path=vc_p,
                    hardsub=True,
                    prod=True,
                )
                self.assertTrue(manifest.hardsub_enabled)
                self.assertTrue(qa.passed)
            else:
                with self.assertRaises(ExportStageError) as ctx:
                    export_final_file(
                        rm_p,
                        timeline_compiled_path=tl_p,
                        voice_manifest_path=vc_p,
                        hardsub=True,
                        prod=True,
                    )
                self.assertEqual(ctx.exception.code, "FFMPEG_LIBASS_MISSING")
                self.assertFalse((proj / "final.mp4").exists())

            # Even on systems WITH libass, mocking check_ffmpeg_has_libass=False must fail-fast zero-side-effect
            with tempfile.TemporaryDirectory() as tmp2:
                proj2 = Path(tmp2)
                rm2, tl2, vc2 = _make_two_chapter_export_project(proj2, prod_compatible=True)
                with mock.patch("backend.stages.s6_edit_qa_export.check_ffmpeg_has_libass", return_value=False):
                    with self.assertRaises(ExportStageError) as ctx2:
                        export_final_file(rm2, timeline_compiled_path=tl2, voice_manifest_path=vc2, hardsub=True)
                self.assertEqual(ctx2.exception.code, "FFMPEG_LIBASS_MISSING")
                self.assertFalse((proj2 / "final.mp4").exists())
                self.assertFalse((proj2 / "qa_report.json").exists())

    def test_04_bgm_ducking_and_sfx_peak_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            bgm_wav = proj / "bgm_cc0.wav"
            sfx_wav = proj / "sfx_pop.wav"
            _write_tone_wav(bgm_wav, duration_s=1.5, freq_hz=220.0, amplitude=0.3)
            _write_tone_wav(sfx_wav, duration_s=0.3, freq_hz=880.0, amplitude=0.8)
            (proj / "asset_manifest.json").write_text(
                json.dumps(
                    {
                        "assets": [
                            {"asset_id": "bgm_cc0", "path": "bgm_cc0.wav", "license": "cc0", "sha256": sha256_file(bgm_wav)},
                            {"asset_id": "sfx_pop", "path": "sfx_pop.wav", "license": "cc0", "sha256": sha256_file(sfx_wav)},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            manifest, qa = export_final_file(
                rm_p,
                timeline_compiled_path=tl_p,
                voice_manifest_path=vc_p,
                hardsub=False,
                bgm_path=bgm_wav,
                sfx_events=[SfxEvent(path=sfx_wav, at_ms=500, gain_db=-6.0)],
                prod=True,
            )
            self.assertTrue(qa.passed)
            self.assertLess(abs(manifest.audio_duration_ms - 4500), 60)

    def test_05_silent_input_loudnorm_bypass_and_qa_catches_silence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, silent_audio=True, prod_compatible=False)
            # With Room Tone (-55 dBFS) + silent speech, loudnorm runs or bypasses safely without crashing;
            # verify pure silent bypass directly when loudnorm returns -inf
            with mock.patch(
                "backend.stages.s6_edit_qa_export.measure_audio_loudnorm",
                return_value=mock.Mock(
                    input_i=None,
                    input_tp=None,
                    input_lra=None,
                    input_thresh=None,
                    target_offset=None,
                    output_i=None,
                    output_tp=None,
                    normalization_type="silent_bypass",
                ),
            ):
                # Use real LoudnormMeasurementSchema
                from backend.schemas.export import LoudnormMeasurementSchema

                silent_ln = LoudnormMeasurementSchema(normalization_type="silent_bypass")
                with mock.patch(
                    "backend.stages.s6_edit_qa_export.measure_audio_loudnorm",
                    return_value=silent_ln,
                ):
                    manifest, qa = export_final_file(
                        rm_p,
                        timeline_compiled_path=tl_p,
                        voice_manifest_path=vc_p,
                        hardsub=False,
                        fail_on_qa=False,
                    )
            self.assertEqual(manifest.loudnorm.normalization_type, "silent_bypass")
            self.assertTrue(any("LOUDNORM_SILENT_INPUT_BYPASSED" in w for w in manifest.warnings))
            # QA #2 must fail on -55 dBFS Room-Tone-only audio (well below -17 LUFS)
            self.assertEqual(qa.checks[1].status, "FAIL")

    def test_06_prod_gates_tamper_and_symlink_zero_side_effect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=False)
            # 1) stub_dev blocked in --prod with zero side effects
            with self.assertRaises(ExportStageError) as ctx:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx.exception.code, "STUB_RENDERER_FORBIDDEN_IN_PROD")
            self.assertFalse((proj / "final.mp4").exists())
            self.assertFalse((proj / "qa_report.json").exists())

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            # 2) Tampered chapter MP4 sha256 blocked
            (proj / "renders" / "ch01.mp4").write_bytes(b"tampered")
            with self.assertRaises(ExportStageError) as ctx2:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx2.exception.code, "EXPORT_CHAPTER_VIDEO_TAMPERED")
            self.assertFalse((proj / "final.mp4").exists())

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            # 3) Symlinked output target blocked
            outside = Path(tmp) / "outside.mp4"
            outside.write_bytes(b"")
            (proj / "final.mp4").symlink_to(outside)
            with self.assertRaises(ExportStageError) as ctx3:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx3.exception.code, "EXPORT_OUTPUT_SYMLINK")

    def test_07_individual_qa_checks_unit_thresholds(self) -> None:
        # QA #3 black > 200ms and silence > 1.5s
        c3_ok = _check_3_black_and_silence([{"start_s": 0.0, "end_s": 0.15, "duration_s": 0.15}], [])
        self.assertEqual(c3_ok.status, "PASS")
        c3_fail = _check_3_black_and_silence(
            [{"start_s": 1.0, "end_s": 1.35, "duration_s": 0.35}],
            [{"start_s": 2.0, "end_s": 3.8, "duration_s": 1.8}],
        )
        self.assertEqual(c3_fail.status, "FAIL")

        # QA #5 whitelist-aware freeze: editorial_card whitelisted -> PASS, data_chart -> WARN
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, _ = _make_two_chapter_export_project(proj, prod_compatible=True)
            rm_art = RenderManifestArtifact.model_validate_json(rm_p.read_text(encoding="utf-8"))
            tl_art = TimelineCompiledArtifact.model_validate_json(tl_p.read_text(encoding="utf-8"))
            # ch01 [0, 2.5s] is editorial_card (whitelisted); ch02 [2.5, 4.5s] is data_chart (NOT whitelisted)
            c5_wl = _check_5_whitelist_aware_freeze(
                [{"start_s": 0.0, "end_s": 2.5, "duration_s": 2.5}],
                render_manifest=rm_art,
                timeline_artifact=tl_art,
            )
            self.assertEqual(c5_wl.status, "PASS")
            rm_art.chapters[0].beats[0].primitive = "data_chart"
            c5_warn = _check_5_whitelist_aware_freeze(
                [{"start_s": 1.0, "end_s": 4.0, "duration_s": 3.0}],
                render_manifest=rm_art,
                timeline_artifact=tl_art,
            )
            self.assertEqual(c5_warn.status, "WARN")

            # QA #6 missing metadata or unknown license in --prod -> FAIL
            c6_fail = _check_6_dual_disclosure_and_license(
                {"format": {"tags": {}}},
                render_manifest=rm_art,
                asset_manifest={"a1": {"license": "unknown", "sha256": ""}},
                prod=True,
            )
            self.assertEqual(c6_fail.status, "FAIL")

            # QA #4 missing glyph -> FAIL
            rm_art.chapters[0].beats[0].layout_checks[0].missing_glyphs = True
            c4_fail = _check_4_layout_overflow_and_collision(rm_art)
            self.assertEqual(c4_fail.status, "FAIL")

    def test_08_cli_export_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            rc = cli_main(
                [
                    "export",
                    str(rm_p),
                    "--timeline",
                    str(tl_p),
                    "--voice",
                    str(vc_p),
                    "--no-hardsub",
                    "--prod",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((proj / "final.mp4").is_file())
            self.assertTrue((proj / "qa_report.json").is_file())



    def test_09_audit_regressions_silence_eof_freeze_overflow_and_quote_path(self) -> None:
        """Regression tests for Round-1 adversarial fuzz audit findings (P0/P1/P2)."""
        from backend.qa.checks import (
            _check_1_av_sync_and_encoding,
            detect_freeze_intervals,
        )

        # 1. QA#1 exact 50.0ms IEEE-754 boundary (4.000 vs 4.050) must FAIL
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            mp4_p = proj / "renders" / "ch01.mp4"
            probe_50ms = {
                "streams": [
                    {"codec_type": "video", "duration": "4.000", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"},
                    {"codec_type": "audio", "duration": "4.050"},
                ],
                "format": {"duration": "4.050"},
            }
            c1 = _check_1_av_sync_and_encoding(probe_50ms, mp4_path=mp4_p, expected_fps=30)
            self.assertEqual(c1.status, "FAIL")

            # 2. QA#4 overflow_x_px > 0 even when ok=True must FAIL
            rm = RenderManifestArtifact.model_validate_json(rm_p.read_text(encoding="utf-8"))
            rm.chapters[0].beats[0].layout_checks[0].overflow_x_px = 4.0
            c4 = _check_4_layout_overflow_and_collision(rm)
            self.assertEqual(c4.status, "FAIL")

            # 3. EOF freeze (solid static color video running to EOF) must be detected
            frz_mp4 = proj / "static_eof.mp4"
            _write_test_mp4(frz_mp4, duration_s=3.2, fps=30, width=320, height=180, color_mode="smptebars")
            freezes = detect_freeze_intervals(frz_mp4)
            self.assertGreaterEqual(len(freezes), 1)
            self.assertGreater(freezes[0]["duration_s"], 2.5)

            # 4. Non-list assets in asset_manifest.json under --prod must fail with EXPORT_ASSET_MANIFEST_INVALID
            (proj / "asset_manifest.json").write_text(json.dumps({"assets": "corrupt"}), encoding="utf-8")
            with self.assertRaises(ExportStageError) as ctx:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx.exception.code, "EXPORT_ASSET_MANIFEST_INVALID")
            (proj / "asset_manifest.json").unlink()

            # 5. sfx_events with NaN at_ms must raise ExportStageError(EXPORT_INVALID_AUDIO_PARAM)
            sfx_wav = proj / "sfx.wav"
            _write_tone_wav(sfx_wav, duration_s=0.2)
            with self.assertRaises(ExportStageError) as ctx2:
                export_final_file(
                    rm_p,
                    timeline_compiled_path=tl_p,
                    voice_manifest_path=vc_p,
                    hardsub=False,
                    sfx_events=[SfxEvent(path=sfx_wav, at_ms=float("nan"), gain_db=-6.0)],  # type: ignore[arg-type]
                )
            self.assertEqual(ctx2.exception.code, "EXPORT_INVALID_AUDIO_PARAM")

        # 6. Hostile path with single quote + brackets + CJK under live libass hardsub
        if check_ffmpeg_has_libass():
            with tempfile.TemporaryDirectory() as td:
                proj_q = Path(td) / "proj's [中文]:quote"
                proj_q.mkdir()
                rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj_q, prod_compatible=True)
                manifest, qa = export_final_file(
                    rm_p,
                    timeline_compiled_path=tl_p,
                    voice_manifest_path=vc_p,
                    hardsub=True,
                    prod=True,
                )
                self.assertTrue(manifest.hardsub_enabled)
                self.assertTrue(qa.passed)



    def test_10_four_user_confirmed_defects_closed(self) -> None:
        """Verify all 4 user-confirmed defects: single-chapter silence, truncated video, QA#5 overlap, media_stage --prod gate."""
        from backend.qa.checks import _check_1_av_sync_and_encoding

        # 1. Single-chapter silent TTS (ch01 active 2.0s + ch02 silent 2.0s) MUST NOT be masked by Room Tone -> QA#3 FAIL
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            # Replace ch02.wav with 2.0s pure silence and update sha256 in voice manifest
            ch02_wav = proj / "audio" / "ch02.wav"
            _write_silent_wav(ch02_wav, duration_s=2.0)
            vc_data = json.loads(vc_p.read_text(encoding="utf-8"))
            vc_data["chapters"][1]["wav_sha256"] = sha256_file(ch02_wav)
            vc_p.write_text(json.dumps(vc_data), encoding="utf-8")
            manifest, qa = export_final_file(
                rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True, fail_on_qa=False
            )
            c3 = next(c for c in qa.checks if c.check_id == 3)
            self.assertEqual(c3.status, "FAIL", f"Single-chapter silent TTS escaped QA#3: {c3}")
            self.assertFalse(qa.passed)
            self.assertTrue(any("EXPORT_SILENT_CHAPTER_DETECTED" in w for w in manifest.warnings))

        # 2. Truncated chapter video (1.5s video for 2.5s slot) blocked in preflight AND QA#1 checks expected_total_dur_ms
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            trunc_mp4 = proj / "renders" / "ch01.mp4"
            _write_test_mp4(trunc_mp4, duration_s=1.5, fps=30, width=640, height=360)
            rm_data = json.loads(rm_p.read_text(encoding="utf-8"))
            rm_data["chapters"][0]["video_sha256"] = sha256_file(trunc_mp4)
            rm_p.write_text(json.dumps(rm_data), encoding="utf-8")
            with self.assertRaises(ExportStageError) as ctx:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx.exception.code, "EXPORT_CHAPTER_VIDEO_DURATION_MISMATCH")

            # Also test QA#1 directly with 3.0s truncated video+audio vs 5000ms expected_total_dur_ms
            probe_trunc = {
                "streams": [
                    {"codec_type": "video", "duration": "3.000", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"},
                    {"codec_type": "audio", "duration": "3.010"},
                ],
                "format": {"duration": "3.010"},
            }
            c1 = _check_1_av_sync_and_encoding(probe_trunc, mp4_path=trunc_mp4, expected_fps=30, expected_total_dur_ms=5000)
            self.assertEqual(c1.status, "FAIL")

        # 3. QA#5 whitelist-adjacent freeze: 2.80s in editorial_card + 0.15s in data_chart -> PASS (not false-positive WARN)
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, _ = _make_two_chapter_export_project(proj, prod_compatible=True)
            rm = RenderManifestArtifact.model_validate_json(rm_p.read_text(encoding="utf-8"))
            tl = TimelineCompiledArtifact.model_validate_json(tl_p.read_text(encoding="utf-8"))
            # ch01 (0..2.5s) is editorial_card (whitelisted), ch02 (2.5..4.5s) -> set to data_chart (non-whitelisted)
            rm.chapters[1].beats[0].primitive = "data_chart"
            # Freeze 0.0..2.65s: 2.50s in editorial_card, only 0.15s in data_chart -> MUST PASS
            c5_pass = _check_5_whitelist_aware_freeze(
                [{"start_s": 0.0, "end_s": 2.65, "duration_s": 2.65}],
                render_manifest=rm,
                timeline_artifact=tl,
            )
            self.assertEqual(c5_pass.status, "PASS", f"False-positive WARN on 0.15s spillover: {c5_pass}")
            # Now make ch01 non-whitelisted too: 2.65s non-whitelisted -> MUST WARN
            rm.chapters[0].beats[0].primitive = "data_chart"
            c5_warn = _check_5_whitelist_aware_freeze(
                [{"start_s": 0.0, "end_s": 2.65, "duration_s": 2.65}],
                render_manifest=rm,
                timeline_artifact=tl,
            )
            self.assertEqual(c5_warn.status, "WARN")

        # 4. --prod asset license gate cannot be bypassed by deleting/emptying asset_manifest.json when media_stage exists
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            rm_data = json.loads(rm_p.read_text(encoding="utf-8"))
            rm_data["chapters"][0]["beats"][0]["primitive"] = "media_stage"
            rm_data["chapters"][0]["beats"][0]["media_asset_id"] = "hero_img"
            rm_p.write_text(json.dumps(rm_data), encoding="utf-8")
            # Missing asset_manifest.json -> blocked
            with self.assertRaises(ExportStageError) as ctx_m1:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx_m1.exception.code, "EXPORT_ASSET_MANIFEST_REQUIRED")
            # Empty {"assets": []} -> blocked
            (proj / "asset_manifest.json").write_text(json.dumps({"assets": []}), encoding="utf-8")
            with self.assertRaises(ExportStageError) as ctx_m2:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx_m2.exception.code, "EXPORT_ASSET_MANIFEST_REQUIRED")
            # QA#6 directly with empty asset_manifest and media_stage beat -> FAIL
            rm_obj = RenderManifestArtifact.model_validate(rm_data)
            c6 = _check_6_dual_disclosure_and_license(
                {"format": {"tags": {"comment": "AI-Assisted Video | Generated by KnowFlow Studio"}}},
                render_manifest=rm_obj,
                asset_manifest={},
                prod=True,
            )
            self.assertEqual(c6.status, "FAIL")



    def test_11_bgm_silent_speech_allowlist_and_p2_hardening(self) -> None:
        """Verify BGM cannot mask silent speech, --prod license allowlist, 48kHz QA#1, fps preflight, and atomic sidecars."""
        from backend.qa.checks import _check_1_av_sync_and_encoding

        # 1. Single-chapter silent TTS + BGM under --prod -> QA#3 MUST FAIL (BGM cannot mask silent speech)
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            bgm_wav = proj / "bgm.wav"
            _write_tone_wav(bgm_wav, duration_s=5.0, freq_hz=220.0, amplitude=0.15)
            (proj / "asset_manifest.json").write_text(
                json.dumps({"assets": [{"asset_id": "bgm_cc0", "path": "bgm.wav", "license": "cc0", "sha256": sha256_file(bgm_wav)}]}),
                encoding="utf-8",
            )
            ch02_wav = proj / "audio" / "ch02.wav"
            _write_silent_wav(ch02_wav, duration_s=2.0)
            vc_data = json.loads(vc_p.read_text(encoding="utf-8"))
            vc_data["chapters"][1]["wav_sha256"] = sha256_file(ch02_wav)
            vc_p.write_text(json.dumps(vc_data), encoding="utf-8")

            with self.assertRaises(ExportStageError) as ctx_bgm1:
                export_final_file(
                    rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p,
                    hardsub=False, prod=True, bgm_path=bgm_wav, bgm_gain_db=-18.0, fail_on_qa=True,
                )
            self.assertEqual(ctx_bgm1.exception.code, "EXPORT_QA_FAILED")
            qa_data = json.loads((proj / "qa_report.json").read_text(encoding="utf-8"))
            c3 = next(c for c in qa_data["checks"] if c["check_id"] == 3)
            self.assertEqual(c3["status"], "FAIL")

        # 2. All-silent TTS + BGM under --prod -> QA#3 MUST FAIL
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, silent_audio=True, prod_compatible=True)
            bgm_wav = proj / "bgm.wav"
            _write_tone_wav(bgm_wav, duration_s=5.0, freq_hz=220.0, amplitude=0.15)
            (proj / "asset_manifest.json").write_text(
                json.dumps({"assets": [{"asset_id": "bgm_cc0", "path": "bgm.wav", "license": "cc0", "sha256": sha256_file(bgm_wav)}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ExportStageError) as ctx_bgm2:
                export_final_file(
                    rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p,
                    hardsub=False, prod=True, bgm_path=bgm_wav, bgm_gain_db=-18.0, fail_on_qa=True,
                )
            self.assertEqual(ctx_bgm2.exception.code, "EXPORT_QA_FAILED")

        # 3. --prod license allowlist rejects all_rights_reserved and cc-by-nc
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            for bad_lic in ("all_rights_reserved", "cc-by-nc", "proprietary"):
                (proj / "asset_manifest.json").write_text(
                    json.dumps({"assets": [{"asset_id": "a1", "license": bad_lic, "sha256": "a" * 64}]}),
                    encoding="utf-8",
                )
                with self.assertRaises(ExportStageError) as ctx_lic:
                    export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
                self.assertEqual(ctx_lic.exception.code, "EXPORT_LICENSE_BLOCKED")
            # QA#6 directly also rejects all_rights_reserved
            rm_obj = RenderManifestArtifact.model_validate_json(rm_p.read_text(encoding="utf-8"))
            c6 = _check_6_dual_disclosure_and_license(
                {"format": {"tags": {"comment": "AI-Assisted Video | Generated by KnowFlow Studio"}}},
                render_manifest=rm_obj,
                asset_manifest={"a1": {"license": "all_rights_reserved", "sha256": "a" * 64}},
                prod=True,
            )
            self.assertEqual(c6.status, "FAIL")

        # 4. QA#1 rejects non-48000 Hz audio sample_rate
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            mp4_p = proj / "renders" / "ch01.mp4"
            probe_22k = {
                "streams": [
                    {"codec_type": "video", "duration": "4.500", "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"},
                    {"codec_type": "audio", "duration": "4.500", "sample_rate": "22050"},
                ],
                "format": {"duration": "4.500"},
            }
            c1 = _check_1_av_sync_and_encoding(probe_22k, mp4_path=mp4_p, expected_fps=30, expected_total_dur_ms=4500)
            self.assertEqual(c1.status, "FAIL")
            self.assertIn("48000", c1.summary)

        # 5. Preflight rejects timeline.fps != render_manifest.fps
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            tl_data = json.loads(tl_p.read_text(encoding="utf-8"))
            tl_data["fps"] = 24
            tl_data["chapters"][0]["fps"] = 24
            tl_data["chapters"][0]["breathing_tail_frames"] = 12
            tl_data["chapters"][0]["beats"][0]["end_frame"] = 60
            tl_data["chapters"][0]["beats"][0]["frame_count"] = 60
            tl_data["chapters"][0]["beats"][0]["breathing_tail_frames"] = 12
            tl_data["chapters"][1]["fps"] = 24
            tl_data["chapters"][1]["beats"][0]["end_frame"] = 48
            tl_data["chapters"][1]["beats"][0]["frame_count"] = 48
            tl_p.write_text(json.dumps(tl_data), encoding="utf-8")
            with self.assertRaises(ExportStageError) as ctx_fps:
                export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
            self.assertEqual(ctx_fps.exception.code, "EXPORT_FPS_MISMATCH")

        # 6. Mux failure leaves ZERO residual captions.ass / captions.srt in project_dir
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            rm_p, tl_p, vc_p = _make_two_chapter_export_project(proj, prod_compatible=True)
            with mock.patch("backend.stages.s6_edit_qa_export._compose_final_mp4", side_effect=ExportStageError("EXPORT_MUX_FAILED", "simulated mux crash")):
                with self.assertRaises(ExportStageError) as ctx_mux:
                    export_final_file(rm_p, timeline_compiled_path=tl_p, voice_manifest_path=vc_p, hardsub=False, prod=True)
                self.assertEqual(ctx_mux.exception.code, "EXPORT_MUX_FAILED")
            self.assertFalse((proj / "captions.ass").exists())
            self.assertFalse((proj / "captions.srt").exists())
            self.assertFalse((proj / "final.mp4").exists())



    def test_12_round7_duplicate_id_pathless_and_fail_on_qa_atomicity(self) -> None:
        from backend.stages.s6_render import RenderStageError, _load_asset_manifest, _resolve_media_asset
        from backend.stages.s6_edit_qa_export import _load_asset_manifest_checked

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            _make_two_chapter_export_project(proj, prod_compatible=True)

            # 1. Duplicate asset_id shadowing blocked under --prod in both Stage 6a and Stage 6b
            dup_manifest = proj / "asset_manifest.json"
            dup_manifest.write_text(
                json.dumps(
                    {
                        "assets": [
                            {"asset_id": "dup_1", "kind": "image", "path": "assets/a.png", "license": "all_rights_reserved", "sha256": "a" * 64},
                            {"asset_id": "dup_1", "kind": "image", "path": "assets/a.png", "license": "cc0", "sha256": "a" * 64},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RenderStageError) as r_ctx:
                _load_asset_manifest(proj, prod=True)
            self.assertEqual(r_ctx.exception.code, "RENDER_MEDIA_MANIFEST_INVALID")

            with self.assertRaises(ExportStageError) as e_ctx:
                _load_asset_manifest_checked(proj, prod=True)
            self.assertEqual(e_ctx.exception.code, "EXPORT_ASSET_MANIFEST_INVALID")

            # 2. Empty path="" in Stage 6a _resolve_media_asset blocked under --prod
            assets_dir = proj / "assets"
            assets_dir.mkdir(exist_ok=True)
            (assets_dir / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
            with self.assertRaises(RenderStageError) as r2_ctx:
                _resolve_media_asset(
                    "pic.png",
                    project_dir=proj,
                    asset_manifest={"pic.png": {"asset_id": "pic.png", "path": "", "license": "cc0", "sha256": "a" * 64}},
                    prod=True,
                )
            self.assertEqual(r2_ctx.exception.code, "RENDER_MEDIA_MANIFEST_INVALID")

            # 3. Pathless manifest entry cannot authorize external BGM under --prod
            ext_bgm = Path(td) / "ext_bgm.wav"
            _write_tone_wav(ext_bgm, duration_s=2.0, freq_hz=220.0)
            ext_sha = sha256_file(ext_bgm)
            dup_manifest.write_text(
                json.dumps(
                    {
                        "assets": [
                            {"asset_id": "ghost_bgm", "kind": "bgm", "license": "cc0", "sha256": ext_sha},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ExportStageError) as bgm_ctx:
                export_final_file(
                    proj / "06_render_manifest.json",
                    hardsub=False,
                    prod=True,
                    bgm_path=ext_bgm,
                    fail_on_qa=True,
                )
            self.assertEqual(bgm_ctx.exception.code, "EXPORT_AUDIO_LICENSE_UNVERIFIED")

            # 4. fail_on_qa=True leaves NO final.mp4 / captions.ass / captions.srt / 06_export_manifest.json
            dup_manifest.unlink()
            ch2_wav = proj / "audio" / "ch02.wav"
            _write_silent_wav(ch2_wav, duration_s=2.0)
            vm_path = proj / "04_voice_manifest.json"
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            vm["chapters"][1]["wav_sha256"] = sha256_file(ch2_wav)
            vm_path.write_text(json.dumps(vm, indent=2), encoding="utf-8")
            with self.assertRaises(ExportStageError) as qa_ctx:
                export_final_file(
                    proj / "06_render_manifest.json",
                    hardsub=False,
                    prod=False,
                    fail_on_qa=True,
                )
            self.assertEqual(qa_ctx.exception.code, "EXPORT_QA_FAILED")
            self.assertFalse((proj / "final.mp4").exists())
            self.assertFalse((proj / "captions.ass").exists())
            self.assertFalse((proj / "captions.srt").exists())
            self.assertFalse((proj / "06_export_manifest.json").exists())
            self.assertTrue((proj / "qa_report.json").exists())


if __name__ == "__main__":
    unittest.main()
