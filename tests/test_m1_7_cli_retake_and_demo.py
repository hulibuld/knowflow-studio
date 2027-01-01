"""M1-7 tests: CLI `run`/`retake`, dual-hash cascading invalidation, orphan/new beat sync, honest `--demo`, and 3-min example."""

from __future__ import annotations

import io
import json
import math
import shutil
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from typing import List, Optional

from backend.cli.main import main as cli_main
from backend.core.storage import sha256_file
from backend.providers.tts.base import PronStrategy, TtsProvider, TtsResult
from backend.schemas.script import CompiledChapterScriptSchema
from backend.stages.orchestrator import (
    DEMO_REPLAY_NOTICE,
    PipelineError,
    retake_chapter,
    run_demo,
    run_pipeline,
)


def _make_wav_bytes(duration_s: float, *, base_hz: float = 220.0, sample_rate: int = 48000) -> bytes:
    n_samples = int(round(duration_s * sample_rate))
    frames = bytearray()
    for i in range(n_samples):
        t = i / sample_rate
        env = 0.60 + 0.35 * math.sin(2.0 * math.pi * 4.5 * t)
        if i < 960:
            env *= i / 960.0
        elif i > n_samples - 960:
            env *= max(0.0, (n_samples - i) / 960.0)
        sig = 0.6 * math.sin(2.0 * math.pi * base_hz * t) + 0.3 * math.sin(2.0 * math.pi * (base_hz * 2.01) * t)
        val = int(max(-32767, min(32767, round(sig * env * 0.20 * 32767))))
        frames.extend(struct.pack("<hh", val, val))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class _FailIfCalledTtsProvider(TtsProvider):
    name = "fail_if_called_spy"
    model = "spy_v1"
    dev_only = False

    def synthesize_chapter(
        self,
        chapter: CompiledChapterScriptSchema,
        *,
        voice_id: str,
        prod: bool = False,
        pron_strategy: Optional[PronStrategy] = None,
        ref_audio_path: Optional[Path] = None,
        ref_text: Optional[str] = None,
    ) -> TtsResult:
        raise AssertionError(f"TTS provider MUST NOT be called on storyboard-only retake! Got {chapter.chapter_id}")


class _SpyTtsProvider(TtsProvider):
    name = "spy_tts"
    model = "spy_v1"
    dev_only = False

    def __init__(self, duration_s: float = 8.0) -> None:
        self.duration_s = duration_s
        self.called_chapters: List[str] = []

    def synthesize_chapter(
        self,
        chapter: CompiledChapterScriptSchema,
        *,
        voice_id: str,
        prod: bool = False,
        pron_strategy: Optional[PronStrategy] = None,
        ref_audio_path: Optional[Path] = None,
        ref_text: Optional[str] = None,
    ) -> TtsResult:
        self.called_chapters.append(chapter.chapter_id)
        wav_bytes = _make_wav_bytes(self.duration_s, base_hz=240.0)
        return TtsResult(
            provider=self.name,
            model=self.model,
            voice_id=voice_id,
            audio_bytes=wav_bytes,
            audio_format="wav",
            synthesized_text="".join(b.spoken for b in chapter.beats),
            pron_strategy_used="none",
            cost_usd=0.0,
            sample_rate=48000,
        )


class TestM17CliRetakeAndDemo(unittest.TestCase):
    def test_01_honest_offline_demo_under_60s_and_integrity_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "demo_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["run", "--demo", "--job-dir", str(out_dir), "--no-hardsub", "--scale", "0.5", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["demo_mode"])
            self.assertEqual(payload["demo_replay_notice"], DEMO_REPLAY_NOTICE)
            self.assertEqual(payload["replayed_stages"], ["s2_script", "s3_storyboard", "s4_voice"])
            self.assertEqual(payload["executed_stages"], ["s5_align", "s6_render", "s6_export"])
            self.assertTrue(payload["qa_passed"])
            self.assertLess(payload["elapsed_s"], 60.0)
            self.assertTrue((out_dir / "final.mp4").is_file())
            self.assertTrue((out_dir / "telemetry.json").is_file())
            tel = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertTrue(any(ev.get("event_type") == "demo_replay_notice" for ev in tel.get("events", [])))

            # --demo --prod MUST be forbidden
            with self.assertRaises(PipelineError) as prod_ctx:
                run_demo(Path(td) / "demo_prod", prod=True, hardsub=False)
            self.assertEqual(prod_ctx.exception.code, "DEMO_PROD_FORBIDDEN")

            # Tampered fixture SHA-256 MUST fail-closed
            bad_fix = Path(td) / "tampered_fixture"
            shutil.copytree(Path("fixtures/demo_science"), bad_fix)
            (bad_fix / "02_script.md").write_text("# tampered\n", encoding="utf-8")
            with self.assertRaises(PipelineError) as tamp_ctx:
                run_demo(Path(td) / "demo_tamp", fixture_dir=bad_fix, hardsub=False)
            self.assertEqual(tamp_ctx.exception.code, "DEMO_INTEGRITY_ERROR")

    def test_02_retake_storyboard_only_skips_tts_and_preserves_ch02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            ch01_wav_before = sha256_file(proj / "audio" / "ch01.wav")
            ch02_wav_before = sha256_file(proj / "audio" / "ch02.wav")
            ch02_mp4_before = sha256_file(proj / "renders" / "ch02.mp4")

            # Modify ONLY ch01 storyboard title
            sb_p = proj / "03_storyboard.yaml"
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8").replace("瑞利散射核心机制", "瑞利散射光学原理解析"),
                encoding="utf-8",
            )

            res = retake_chapter(
                proj,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertFalse(res.audio_hash_changed)
            self.assertTrue(res.visual_hash_changed)
            self.assertIn("s4_voice", res.skipped_stages)
            self.assertIn("s6_render", res.executed_stages)
            self.assertIn("s6_export", res.executed_stages)
            self.assertTrue(res.qa_passed)
            self.assertEqual(sha256_file(proj / "audio" / "ch01.wav"), ch01_wav_before)
            self.assertEqual(sha256_file(proj / "audio" / "ch02.wav"), ch02_wav_before)
            self.assertEqual(sha256_file(proj / "renders" / "ch02.mp4"), ch02_mp4_before)

    def test_03_retake_script_edit_cascades_dual_hash_and_isolates_ch02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            ch02_wav_before = sha256_file(proj / "audio" / "ch02.wav")
            ch02_mp4_before = sha256_file(proj / "renders" / "ch02.mp4")

            # Edit ch01 spoken script text -> changes ch01 audio_hash
            sc_p = proj / "02_script.md"
            sc_p.write_text(
                sc_p.read_text(encoding="utf-8").replace("呈现澄澈蔚蓝", "呈现深邃明净的蔚蓝色"),
                encoding="utf-8",
            )

            spy_tts = _SpyTtsProvider(duration_s=8.0)  # changed from 7.0s -> 8.0s
            res = retake_chapter(
                proj,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=spy_tts,
            )
            self.assertTrue(res.audio_hash_changed)
            self.assertTrue(res.audio_dur_changed)
            self.assertEqual(spy_tts.called_chapters, ["ch01"])
            self.assertIn("s3_storyboard", res.dirty_stages)
            self.assertIn("s4_voice", res.dirty_stages)
            self.assertIn("s5_align", res.dirty_stages)
            self.assertIn("s6_render", res.dirty_stages)
            self.assertIn("s6_export", res.dirty_stages)
            self.assertTrue(res.qa_passed)
            self.assertEqual(sha256_file(proj / "audio" / "ch02.wav"), ch02_wav_before)
            self.assertEqual(sha256_file(proj / "renders" / "ch02.mp4"), ch02_mp4_before)

    def test_04_retake_full_file_syntax_gate_catches_broken_ch02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            s2_before = sha256_file(proj / "02_script_compiled.json")
            s3_before = sha256_file(proj / "03_storyboard_compiled.json")

            # Corrupt ch02 YAML syntax while retaking ch01
            sb_p = proj / "03_storyboard.yaml"
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8") + "\n  - chapter_id: [unclosed_yaml\n",
                encoding="utf-8",
            )
            with self.assertRaises(PipelineError) as ctx:
                retake_chapter(
                    proj,
                    chapter_id="ch01",
                    aligner_provider="synthetic_dev",
                    render_stack="stub_dev",
                    hardsub=False,
                )
            self.assertEqual(ctx.exception.code, "STORYBOARD_YAML_SYNTAX_ERROR")
            # Compiled artifacts untouched on failed syntax gate
            self.assertEqual(sha256_file(proj / "02_script_compiled.json"), s2_before)
            self.assertEqual(sha256_file(proj / "03_storyboard_compiled.json"), s3_before)

    def test_05_retake_orphan_and_new_beat_fail_fast_and_sync_storyboard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            # Add a user comment in 03_storyboard.yaml to verify comment preservation
            sb_p = proj / "03_storyboard.yaml"
            sb_text = "# KEEP_THIS_USER_COMMENT\n" + sb_p.read_text(encoding="utf-8")
            sb_p.write_text(sb_text, encoding="utf-8")

            # Replace ch01 [b02] with [b03] in 02_script.md -> b03 missing in storyboard, b02 orphan
            sc_p = proj / "02_script.md"
            sc_p.write_text(
                sc_p.read_text(encoding="utf-8").replace("### Beat [b02]", "### Beat [b03]", 1),
                encoding="utf-8",
            )

            # Default fail-fast
            with self.assertRaises(PipelineError) as ctx:
                retake_chapter(
                    proj,
                    chapter_id="ch01",
                    aligner_provider="synthetic_dev",
                    render_stack="stub_dev",
                    hardsub=False,
                )
            self.assertEqual(ctx.exception.code, "RETAKE_BEAT_MISMATCH")
            self.assertIn("ch01/b03", ctx.exception.message)
            self.assertIn("ch01/b02", ctx.exception.message)

            # With --sync-storyboard: preserves comment, creates .bak, prunes orphan, scaffolds new beat
            spy_tts = _SpyTtsProvider(duration_s=7.5)
            res = retake_chapter(
                proj,
                chapter_id="ch01",
                sync_storyboard=True,
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=spy_tts,
            )
            self.assertTrue(res.synced_storyboard)
            self.assertTrue(res.qa_passed)
            self.assertTrue((proj / "03_storyboard.yaml.bak").is_file())
            updated_sb = sb_p.read_text(encoding="utf-8")
            self.assertIn("# KEEP_THIS_USER_COMMENT", updated_sb)
            self.assertIn("beat_id: b03", updated_sb)

    def test_06_retake_non_target_chapter_edit_marked_dirty_not_recomputed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            ch02_mp4_before = sha256_file(proj / "renders" / "ch02.mp4")

            # Edit BOTH ch01 and ch02 storyboard titles (both valid)
            sb_p = proj / "03_storyboard.yaml"
            sb_text = (
                sb_p.read_text(encoding="utf-8")
                .replace("瑞利散射核心机制", "瑞利散射新标题")
                .replace("正午蓝天与黄昏晚霞", "正午与黄昏光谱对比")
            )
            sb_p.write_text(sb_text, encoding="utf-8")

            res = retake_chapter(
                proj,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertEqual(res.dirty_non_target_chapters, ["ch02"])
            self.assertEqual(sha256_file(proj / "renders" / "ch02.mp4"), ch02_mp4_before)
            job_state = json.loads((proj / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(job_state["chapters"]["ch02"]["stage_status"]["s6_export"], "dirty")
            self.assertEqual(job_state["chapters"]["ch01"]["stage_status"]["s6_export"], "clean")

    def test_07_cli_run_stage_slice_and_3min_example_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "slice_proj"
            shutil.copytree(Path("fixtures/demo_science"), proj)
            res = run_pipeline(proj, from_stage="s2", until_stage="s3")
            self.assertEqual(res.executed_stages, ["s2_script", "s3_storyboard"])
            self.assertIn("s4_voice", res.skipped_stages)

            with self.assertRaises(PipelineError) as bad_ctx:
                run_pipeline(proj, from_stage="s6_export", until_stage="s2_script")
            self.assertEqual(bad_ctx.exception.code, "PIPELINE_INVALID_STAGE")

        # Verify examples/first_3min_video/ Gate 1 artifact integrity
        ex_dir = Path("examples/first_3min_video")
        self.assertTrue((ex_dir / "final.mp4").is_file())
        self.assertTrue((ex_dir / "qa_report.json").is_file())
        self.assertTrue((ex_dir / "06_export_manifest.json").is_file())
        qa = json.loads((ex_dir / "qa_report.json").read_text(encoding="utf-8"))
        exp = json.loads((ex_dir / "06_export_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(qa["passed"])
        self.assertGreaterEqual(exp["video_duration_ms"], 179000)



    def test_08_round1_min_dur_realign_run_symlinks_and_provenance_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            run_demo(proj, hardsub=False, scale=0.5)

            tl_before = sha256_file(proj / "05_timeline_compiled.json")
            ch02_mp4_before = sha256_file(proj / "renders" / "ch02.mp4")

            # 1. Changing primitive_min_dur_ms without changing audio_hash MUST re-run Stage 5 (not TTS!)
            sb_p = proj / "03_storyboard.yaml"
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8").replace("primitive_min_dur_ms: 3000", "primitive_min_dur_ms: 4800", 1),
                encoding="utf-8",
            )
            res = retake_chapter(
                proj,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertFalse(res.audio_hash_changed)
            self.assertIn("s4_voice", res.skipped_stages)
            self.assertIn("s5_align", res.executed_stages)
            self.assertNotEqual(sha256_file(proj / "05_timeline_compiled.json"), tl_before)
            self.assertEqual(sha256_file(proj / "renders" / "ch02.mp4"), ch02_mp4_before)

            # 2. run_pipeline MUST reject symlinked 02_script.md and 03_storyboard.yaml
            sym_proj = Path(td) / "sym_proj"
            sym_proj.mkdir()
            ext_script = Path(td) / "ext_script.md"
            ext_script.write_text((proj / "02_script.md").read_text(encoding="utf-8"), encoding="utf-8")
            (sym_proj / "02_script.md").symlink_to(ext_script)
            with self.assertRaises(PipelineError) as s_ctx:
                run_pipeline(sym_proj, until_stage="s2_script")
            self.assertEqual(s_ctx.exception.code, "PIPELINE_SYMLINK_FORBIDDEN")

            (sym_proj / "02_script.md").unlink()
            shutil.copy2(proj / "02_script.md", sym_proj / "02_script.md")
            ext_sb = Path(td) / "ext_sb.yaml"
            ext_sb.write_text((proj / "03_storyboard.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            (sym_proj / "03_storyboard.yaml").symlink_to(ext_sb)
            with self.assertRaises(PipelineError) as sb_ctx:
                run_pipeline(sym_proj, until_stage="s3_storyboard")
            self.assertEqual(sb_ctx.exception.code, "PIPELINE_SYMLINK_FORBIDDEN")

            # 3. Partial retake with unapplied ch02 edit keeps previous source_sha256 (no false provenance)
            sb_sha_before = json.loads((proj / "03_storyboard_compiled.json").read_text(encoding="utf-8"))["source_sha256"]
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8")
                .replace("瑞利散射核心机制", "瑞利散射修订")
                .replace("正午蓝天与黄昏晚霞", "正午黄昏修订"),
                encoding="utf-8",
            )
            res2 = retake_chapter(
                proj,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertEqual(res2.dirty_non_target_chapters, ["ch02"])
            sb_sha_after = json.loads((proj / "03_storyboard_compiled.json").read_text(encoding="utf-8"))["source_sha256"]
            self.assertEqual(sb_sha_after, sb_sha_before)


    def test_09_demo_cli_auto_fallback_no_libass(self) -> None:
        from unittest import mock
        from backend.cli.main import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "demo_nolibass"
            with mock.patch("backend.stages.orchestrator.check_ffmpeg_has_libass", return_value=False):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli_main(["run", "--demo", "--job-dir", str(proj), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["qa_passed"])
            self.assertTrue(payload["demo_mode"])
            self.assertTrue(
                any(w.startswith("DEMO_HARDSUB_FALLBACK_NO_LIBASS") for w in payload["warnings"]),
                f"Expected fallback warning, got: {payload['warnings']}",
            )
            self.assertTrue((proj / "final.mp4").is_file())
            self.assertTrue((proj / "captions.ass").is_file())
            self.assertTrue((proj / "captions.srt").is_file())

    def test_10_cross_stage_cost_budget_and_retake_telemetry(self) -> None:
        from backend.providers.asr.base import AlignerResult, AsrAlignerProvider
        from backend.providers.asr import SyntheticDevAlignerAdapter

        class _CostedTtsProvider(_SpyTtsProvider):
            def __init__(self, cost_per_chapter: float) -> None:
                super().__init__()
                self._cost = cost_per_chapter

            def synthesize_chapter(self, *args, **kwargs):
                res = super().synthesize_chapter(*args, **kwargs)
                from dataclasses import replace as _dc_replace
                return _dc_replace(res, cost_usd=self._cost)

        class _CostedAlignerProvider(AsrAlignerProvider):
            name = "costed_dev"
            dev_only = True

            def __init__(self, cost_per_chapter: float) -> None:
                self._inner = SyntheticDevAlignerAdapter()
                self._cost = cost_per_chapter

            def align_chapter(self, *args, **kwargs) -> AlignerResult:
                res = self._inner.align_chapter(*args, **kwargs)
                return AlignerResult(
                    provider=res.provider,
                    model=res.model,
                    tokens=res.tokens,
                    cost_usd=self._cost,
                    warnings=res.warnings,
                )

        with tempfile.TemporaryDirectory() as td:
            # 1. Cross-stage budget enforcement: S4 spends 0.60 + S5 tries 0.60 > 1.00 -> FAIL!
            proj_over = Path(td) / "over_budget"
            proj_over.mkdir()
            shutil.copy2(Path("fixtures/demo_science/01_source.md"), proj_over / "01_source.md")
            shutil.copy2(Path("fixtures/demo_science/02_script.md"), proj_over / "02_script.md")
            shutil.copy2(Path("fixtures/demo_science/03_storyboard.yaml"), proj_over / "03_storyboard.yaml")
            with self.assertRaises(PipelineError) as ctx:
                run_pipeline(
                    proj_over,
                    until_stage="s5_align",
                    max_cost_usd=1.00,
                    voice_provider_override=_CostedTtsProvider(0.30),
                    aligner_provider_override=_CostedAlignerProvider(0.30),
                )
            self.assertEqual(ctx.exception.code, "COST_BUDGET_EXCEEDED")
            job_over = json.loads((proj_over / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(job_over["status"], "failed")
            tel_over = json.loads((proj_over / "telemetry.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(tel_over["cost"]["spent_usd"], 1.20, places=4)

            # 2. Within budget (1.50): S4 (0.60) + S5 (0.60) = 1.20 recorded in telemetry.json
            proj_ok = Path(td) / "within_budget"
            proj_ok.mkdir()
            shutil.copy2(Path("fixtures/demo_science/01_source.md"), proj_ok / "01_source.md")
            shutil.copy2(Path("fixtures/demo_science/02_script.md"), proj_ok / "02_script.md")
            shutil.copy2(Path("fixtures/demo_science/03_storyboard.yaml"), proj_ok / "03_storyboard.yaml")
            run_pipeline(
                proj_ok,
                max_cost_usd=1.50,
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_CostedTtsProvider(0.30),
                aligner_provider_override=_CostedAlignerProvider(0.30),
            )
            tel_ok = json.loads((proj_ok / "telemetry.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(tel_ok["cost"]["spent_usd"], 1.20, places=4)
            event_types = {e["event_type"] for e in tel_ok["events"]}
            self.assertIn("s4_chapter_synthesized", event_types)
            self.assertIn("s5_chapter_aligned", event_types)
            self.assertIn("s6_render_chapter_done", event_types)
            self.assertIn("s6_export_complete", event_types)

            # 3. retake_chapter also persists telemetry.json with retake_completed event
            (proj_ok / "telemetry.json").unlink()
            sb_p = proj_ok / "03_storyboard.yaml"
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8").replace("瑞利散射核心机制", "瑞利散射更新"),
                encoding="utf-8",
            )
            retake_chapter(
                proj_ok,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertTrue((proj_ok / "telemetry.json").is_file())
            tel_rt = json.loads((proj_ok / "telemetry.json").read_text(encoding="utf-8"))
            rt_events = {e["event_type"] for e in tel_rt["events"]}
            self.assertIn("retake_completed", rt_events)

    def test_11_job_status_failed_on_error_and_atomic_retake_tts(self) -> None:
        class _BoomTtsProvider(TtsProvider):
            name = "boom_dev"

            def synthesize_chapter(self, *args, **kwargs):
                raise RuntimeError("Simulated mid-synthesis TTS crash")

        with tempfile.TemporaryDirectory() as td:
            # 1. run_pipeline missing 02_script.md -> job.json transitions to failed (not stuck running)
            empty_proj = Path(td) / "empty_proj"
            empty_proj.mkdir()
            with self.assertRaises(PipelineError) as ctx:
                run_pipeline(empty_proj, from_stage="s2_script", until_stage="s2_script")
            self.assertEqual(ctx.exception.code, "PIPELINE_SCRIPT_REQUIRED")
            job_err = json.loads((empty_proj / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(job_err["status"], "failed")
            self.assertTrue((empty_proj / "telemetry.json").is_file())

            # 2. run_demo error -> job.json transitions to failed
            demo_err = Path(td) / "demo_err"
            with self.assertRaises(PipelineError):
                run_demo(demo_err, hardsub=False, scale=0.5, bgm_path=Path(td) / "nonexistent_bgm.wav")
            job_demo_err = json.loads((demo_err / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(job_demo_err["status"], "failed")

            # 3. retake_chapter isolated TTS crash leaves 04_voice_manifest.json & all WAVs 100% intact
            proj = Path(td) / "atomic_retake"
            run_demo(proj, hardsub=False, scale=0.5)
            vm_before = (proj / "04_voice_manifest.json").read_text(encoding="utf-8")
            ch01_wav_before = sha256_file(proj / "audio" / "ch01.wav")
            ch02_wav_before = sha256_file(proj / "audio" / "ch02.wav")

            sc_p = proj / "02_script.md"
            sc_p.write_text(
                sc_p.read_text(encoding="utf-8").replace("到了黄昏日落", "到了傍晚日落"),
                encoding="utf-8",
            )
            with self.assertRaises(Exception):
                retake_chapter(
                    proj,
                    chapter_id="ch02",
                    aligner_provider="synthetic_dev",
                    render_stack="stub_dev",
                    encode_stub_mp4=True,
                    scale=0.5,
                    hardsub=False,
                    voice_provider_override=_BoomTtsProvider(),
                )
            # job.json must be failed (not stuck running)
            job_rt_err = json.loads((proj / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(job_rt_err["status"], "failed")
            # 04_voice_manifest.json and BOTH wavs must remain untouched!
            self.assertEqual((proj / "04_voice_manifest.json").read_text(encoding="utf-8"), vm_before)
            self.assertEqual(sha256_file(proj / "audio" / "ch01.wav"), ch01_wav_before)
            self.assertEqual(sha256_file(proj / "audio" / "ch02.wav"), ch02_wav_before)

    def test_12_round4_audit_hardening(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            # 1. Symlinked audio/ dir in retake_chapter MUST be rejected before os.replace
            proj_sym = Path(td) / "proj_sym_audio"
            run_demo(proj_sym, hardsub=False, scale=0.5)
            ext_audio = Path(td) / "ext_audio"
            shutil.move(str(proj_sym / "audio"), str(ext_audio))
            (proj_sym / "audio").symlink_to(ext_audio)
            ext_wav_before = sha256_file(ext_audio / "ch01.wav")

            sc_p = proj_sym / "02_script.md"
            sc_p.write_text(
                sc_p.read_text(encoding="utf-8").replace("晴朗的白天天空", "万里无云的白天天空"),
                encoding="utf-8",
            )
            with self.assertRaises(PipelineError) as sym_ctx:
                retake_chapter(
                    proj_sym,
                    chapter_id="ch01",
                    aligner_provider="synthetic_dev",
                    render_stack="stub_dev",
                    encode_stub_mp4=True,
                    scale=0.5,
                    hardsub=False,
                    voice_provider_override=_SpyTtsProvider(),
                )
            self.assertIn(sym_ctx.exception.code, {"PIPELINE_SYMLINK_FORBIDDEN", "PIPELINE_PATH_ESCAPE"})
            self.assertEqual(sha256_file(ext_audio / "ch01.wav"), ext_wav_before)

            # 2. Manifest write failure after os.replace MUST roll back audio/<ch>.wav
            proj_rb = Path(td) / "proj_rollback"
            run_demo(proj_rb, hardsub=False, scale=0.5)
            wav_before = sha256_file(proj_rb / "audio" / "ch01.wav")
            vm_before = (proj_rb / "04_voice_manifest.json").read_text(encoding="utf-8")
            sc_rb = proj_rb / "02_script.md"
            sc_rb.write_text(
                sc_rb.read_text(encoding="utf-8").replace("晴朗的白天天空", "深秋晴朗的白天天空"),
                encoding="utf-8",
            )
            from backend.stages import orchestrator as _orch
            real_write_json = _orch.atomic_write_json

            def _fail_on_voice_manifest(path, data, *args, **kwargs):
                if Path(path).name == "04_voice_manifest.json":
                    raise OSError("Simulated disk full writing 04_voice_manifest.json")
                return real_write_json(path, data, *args, **kwargs)

            with mock.patch("backend.stages.orchestrator.atomic_write_json", side_effect=_fail_on_voice_manifest):
                with self.assertRaises(OSError):
                    retake_chapter(
                        proj_rb,
                        chapter_id="ch01",
                        aligner_provider="synthetic_dev",
                        render_stack="stub_dev",
                        encode_stub_mp4=True,
                        scale=0.5,
                        hardsub=False,
                        voice_provider_override=_SpyTtsProvider(),
                    )
            self.assertEqual(sha256_file(proj_rb / "audio" / "ch01.wav"), wav_before)
            self.assertEqual((proj_rb / "04_voice_manifest.json").read_text(encoding="utf-8"), vm_before)

            # 3. until_stage="s6_render" MUST NOT mark s6_export as "clean" in job.json
            proj_r = Path(td) / "proj_until_render"
            proj_r.mkdir()
            shutil.copy2(Path("fixtures/demo_science/01_source.md"), proj_r / "01_source.md")
            shutil.copy2(Path("fixtures/demo_science/02_script.md"), proj_r / "02_script.md")
            shutil.copy2(Path("fixtures/demo_science/03_storyboard.yaml"), proj_r / "03_storyboard.yaml")
            run_pipeline(
                proj_r,
                until_stage="s6_render",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                scale=0.5,
                voice_provider_override=_SpyTtsProvider(),
            )
            job_r = json.loads((proj_r / "job.json").read_text(encoding="utf-8"))
            self.assertNotEqual(job_r["chapters"]["ch01"]["stage_status"].get("s6_export"), "clean")
            self.assertFalse((proj_r / "final.mp4").exists())

            # 4. Re-running run_pipeline with a new max_cost_usd updates job.json.max_cost_usd
            run_pipeline(proj_r, until_stage="s2_script", max_cost_usd=10.0)
            self.assertEqual(json.loads((proj_r / "job.json").read_text(encoding="utf-8"))["max_cost_usd"], 10.0)
            run_pipeline(proj_r, until_stage="s2_script", max_cost_usd=0.5)
            self.assertEqual(json.loads((proj_r / "job.json").read_text(encoding="utf-8"))["max_cost_usd"], 0.5)


    def test_13_round5_rollback_provider_errors_and_scale_inherit(self) -> None:
        import os
        from unittest import mock
        from backend.cli.main import main as cli_main
        from backend.providers.tts.base import TtsError

        class _TtsErrorProvider(TtsProvider):
            name = "tts_err_dev"

            def synthesize_chapter(self, *args, **kwargs):
                raise TtsError("TTS_API_KEY_MISSING", "Simulated missing API key")

        with tempfile.TemporaryDirectory() as td:
            # 1. Stage 4 TTS failure MUST NOT leave 02_script_compiled.json / 03_storyboard_compiled.json desynced
            proj = Path(td) / "desync_check"
            run_demo(proj, hardsub=False, scale=0.5)
            sc_before = (proj / "02_script_compiled.json").read_text(encoding="utf-8")
            sb_before = (proj / "03_storyboard_compiled.json").read_text(encoding="utf-8")
            vm_before = (proj / "04_voice_manifest.json").read_text(encoding="utf-8")

            sc_md = proj / "02_script.md"
            sc_md.write_text(
                sc_md.read_text(encoding="utf-8").replace("晴朗的白天天空", "万里晴空的白天天空"),
                encoding="utf-8",
            )
            with self.assertRaises(PipelineError) as err_ctx:
                retake_chapter(
                    proj,
                    chapter_id="ch01",
                    aligner_provider="synthetic_dev",
                    render_stack="stub_dev",
                    encode_stub_mp4=True,
                    hardsub=False,
                    voice_provider_override=_TtsErrorProvider(),
                )
            self.assertEqual(err_ctx.exception.code, "TTS_API_KEY_MISSING")
            self.assertEqual((proj / "02_script_compiled.json").read_text(encoding="utf-8"), sc_before)
            self.assertEqual((proj / "03_storyboard_compiled.json").read_text(encoding="utf-8"), sb_before)
            self.assertEqual((proj / "04_voice_manifest.json").read_text(encoding="utf-8"), vm_before)

            # 2. CLI --json with missing FISH_API_KEY emits structured JSON error (no raw Traceback)
            buf = io.StringIO()
            env_without_fish = {k: v for k, v in os.environ.items() if k != "FISH_API_KEY"}
            with mock.patch.dict(os.environ, env_without_fish, clear=True):
                with mock.patch("sys.stdout", buf):
                    rc = cli_main([
                        "retake",
                        "--chapter", "ch01",
                        "--job-dir", str(proj),
                        "--no-hardsub",
                        "--json",
                    ])
            self.assertEqual(rc, 1)
            err_json = json.loads(buf.getvalue())
            self.assertFalse(err_json["ok"])
            self.assertEqual(err_json["error_code"], "TTS_API_KEY_MISSING")

            # 3. Default retake scale=None inherits existing scale=0.5 (960x540) and preserves untouched ch02.mp4
            proj_sc = Path(td) / "scale_inherit"
            run_demo(proj_sc, hardsub=False, scale=0.5)
            ch02_mp4_before = sha256_file(proj_sc / "renders" / "ch02.mp4")
            sb_p = proj_sc / "03_storyboard.yaml"
            sb_p.write_text(
                sb_p.read_text(encoding="utf-8").replace("瑞利散射核心机制", "瑞利散射尺度继承"),
                encoding="utf-8",
            )
            res = retake_chapter(
                proj_sc,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertTrue(res.qa_passed)
            rm_after = json.loads((proj_sc / "06_render_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(rm_after["scale"], 0.5)
            self.assertEqual(rm_after["width"], 960)
            self.assertEqual(rm_after["height"], 540)
            self.assertEqual(sha256_file(proj_sc / "renders" / "ch02.mp4"), ch02_mp4_before)


    def test_14_round6_post_s4_desync_healing_and_corrupt_json(self) -> None:
        from unittest import mock
        from backend.cli.main import main as cli_main
        from backend.providers.asr.base import AsrError
        from backend.render.engine import RenderError

        with tempfile.TemporaryDirectory() as td:
            # 1. A3a: S4 commits new ch01 audio (5500ms) then S5 fails -> retry MUST self-heal S5 + S6a without re-running S4
            proj_a = Path(td) / "a3a_heal"
            run_demo(proj_a, hardsub=False, scale=0.5)
            ch01_mp4_before = sha256_file(proj_a / "renders" / "ch01.mp4")
            sc_md = proj_a / "02_script.md"
            sc_md.write_text(
                sc_md.read_text(encoding="utf-8").replace("晴朗的白天天空", "蔚蓝晴朗的白天天空"),
                encoding="utf-8",
            )
            tts_5500 = _SpyTtsProvider(duration_s=5.5)
            with mock.patch(
                "backend.stages.orchestrator.compile_timeline_file",
                side_effect=AsrError("ASR_TIMEOUT", "Simulated S5 failure"),
            ):
                with self.assertRaises(PipelineError) as err_ctx:
                    retake_chapter(
                        proj_a,
                        chapter_id="ch01",
                        aligner_provider="synthetic_dev",
                        render_stack="stub_dev",
                        encode_stub_mp4=True,
                        hardsub=False,
                        voice_provider_override=tts_5500,
                    )
            self.assertEqual(err_ctx.exception.code, "ASR_TIMEOUT")
            self.assertEqual(tts_5500.called_chapters, ["ch01"])

            res_retry = retake_chapter(
                proj_a,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertTrue(res_retry.qa_passed)
            self.assertIn("s4_voice", res_retry.skipped_stages)
            self.assertIn("s5_align", res_retry.executed_stages)
            self.assertIn("s6_render", res_retry.executed_stages)
            self.assertNotEqual(sha256_file(proj_a / "renders" / "ch01.mp4"), ch01_mp4_before)
            tl_a = json.loads((proj_a / "05_timeline_compiled.json").read_text(encoding="utf-8"))
            ch01_tl = next(c for c in tl_a["chapters"] if c["chapter_id"] == "ch01")
            self.assertEqual(ch01_tl["chapter_audio_dur_ms"], 5500)

            # 2. A3b: S4 + S5 commit then S6a fails -> retry MUST skip S4/S5 and rebuild S6a
            proj_b = Path(td) / "a3b_heal"
            run_demo(proj_b, hardsub=False, scale=0.5)
            ch01_mp4_b0 = sha256_file(proj_b / "renders" / "ch01.mp4")
            sc_b = proj_b / "02_script.md"
            sc_b.write_text(
                sc_b.read_text(encoding="utf-8").replace("晴朗的白天天空", "高空蔚蓝的白天天空"),
                encoding="utf-8",
            )
            with mock.patch(
                "backend.stages.orchestrator.compile_render_file",
                side_effect=RenderError("RENDER_CRASH", "Simulated S6a crash"),
            ):
                with self.assertRaises(PipelineError) as err_b:
                    retake_chapter(
                        proj_b,
                        chapter_id="ch01",
                        aligner_provider="synthetic_dev",
                        render_stack="stub_dev",
                        encode_stub_mp4=True,
                        hardsub=False,
                        voice_provider_override=_SpyTtsProvider(duration_s=5.8),
                    )
            self.assertEqual(err_b.exception.code, "RENDER_CRASH")
            res_b = retake_chapter(
                proj_b,
                chapter_id="ch01",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertTrue(res_b.qa_passed)
            self.assertIn("s4_voice", res_b.skipped_stages)
            self.assertIn("s5_align", res_b.skipped_stages)
            self.assertIn("s6_render", res_b.executed_stages)
            self.assertNotEqual(sha256_file(proj_b / "renders" / "ch01.mp4"), ch01_mp4_b0)

            # 3. A3c_deep: S4 commits ch01 then S5 fails, then user runs retake --chapter ch02 -> ch01 MUST self-heal too
            proj_c = Path(td) / "a3c_heal"
            run_demo(proj_c, hardsub=False, scale=0.5)
            sc_c = proj_c / "02_script.md"
            sc_c.write_text(
                sc_c.read_text(encoding="utf-8").replace("晴朗的白天天空", "深蓝晴朗的白天天空"),
                encoding="utf-8",
            )
            with mock.patch(
                "backend.stages.orchestrator.compile_timeline_file",
                side_effect=AsrError("ASR_TIMEOUT", "Simulated S5 failure"),
            ):
                with self.assertRaises(PipelineError):
                    retake_chapter(
                        proj_c,
                        chapter_id="ch01",
                        aligner_provider="synthetic_dev",
                        render_stack="stub_dev",
                        encode_stub_mp4=True,
                        hardsub=False,
                        voice_provider_override=_SpyTtsProvider(duration_s=5.5),
                    )
            sb_c = proj_c / "03_storyboard.yaml"
            sb_c.write_text(
                sb_c.read_text(encoding="utf-8").replace("日落时的长路径", "日落长路径更新"),
                encoding="utf-8",
            )
            res_c = retake_chapter(
                proj_c,
                chapter_id="ch02",
                aligner_provider="synthetic_dev",
                render_stack="stub_dev",
                encode_stub_mp4=True,
                hardsub=False,
                voice_provider_override=_FailIfCalledTtsProvider(),
            )
            self.assertTrue(res_c.qa_passed)
            tl_c = json.loads((proj_c / "05_timeline_compiled.json").read_text(encoding="utf-8"))
            rm_c = json.loads((proj_c / "06_render_manifest.json").read_text(encoding="utf-8"))
            ch01_tl_c = next(c for c in tl_c["chapters"] if c["chapter_id"] == "ch01")
            ch01_rm_c = next(c for c in rm_c["chapters"] if c["chapter_id"] == "ch01")
            self.assertEqual(ch01_tl_c["chapter_audio_dur_ms"], 5500)
            self.assertEqual(ch01_rm_c["duration_ms"], ch01_tl_c["chapter_slot_dur_ms"])

            # 4. B2-B5: Corrupt JSON artifacts emit structured --json PipelineError (never uncaught ValidationError)
            for fname, bad_payload in [
                ("02_script_compiled.json", "{not valid json"),
                ("03_storyboard_compiled.json", '{"bad": true}'),
                ("04_voice_manifest.json", "CORRUPT"),
                ("05_timeline_compiled.json", "CORRUPT"),
                ("06_render_manifest.json", "[]"),
            ]:
                proj_bad = Path(td) / f"bad_{fname.replace('.', '_')}"
                run_demo(proj_bad, hardsub=False, scale=0.5)
                (proj_bad / fname).write_text(bad_payload, encoding="utf-8")
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli_main([
                        "retake",
                        "--chapter", "ch01",
                        "--job-dir", str(proj_bad),
                        "--no-hardsub",
                        "--json",
                    ])
                self.assertEqual(rc, 1, f"Expected rc=1 for corrupt {fname}")
                err_json = json.loads(buf.getvalue())
                self.assertFalse(err_json["ok"])
                self.assertEqual(err_json["error_code"], "PIPELINE_ARTIFACT_INVALID")


            # 5. run --json with corrupt or symlinked compiled artifacts emits structured JSON error
            for fname, from_st, bad_payload in [
                ("02_script_compiled.json", "s3_storyboard", "{not valid json"),
                ("06_render_manifest.json", "s6_export", '{"wrong": "schema"}'),
            ]:
                proj_run_bad = Path(td) / f"run_bad_{fname.replace('.', '_')}"
                run_demo(proj_run_bad, hardsub=False, scale=0.5)
                (proj_run_bad / fname).write_text(bad_payload, encoding="utf-8")
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli_main([
                        "run",
                        "--job-dir", str(proj_run_bad),
                        "--from-stage", from_st,
                        "--until-stage", "s6_export",
                        "--aligner-provider", "synthetic_dev",
                        "--render-stack", "stub_dev",
                        "--scale", "0.5",
                        "--no-hardsub",
                        "--json",
                    ])
                self.assertEqual(rc, 1)
                err_json = json.loads(buf.getvalue())
                self.assertFalse(err_json["ok"])
                self.assertEqual(err_json["error_code"], "PIPELINE_ARTIFACT_INVALID")

            # Symlinked compiled artifact in run --json MUST be rejected
            proj_sym = Path(td) / "run_sym"
            run_demo(proj_sym, hardsub=False, scale=0.5)
            ext_f = Path(td) / "ext_render_manifest.json"
            ext_f.write_text((proj_sym / "06_render_manifest.json").read_text(encoding="utf-8"), encoding="utf-8")
            (proj_sym / "06_render_manifest.json").unlink()
            (proj_sym / "06_render_manifest.json").symlink_to(ext_f)
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main([
                    "run",
                    "--job-dir", str(proj_sym),
                    "--from-stage", "s6_export",
                    "--until-stage", "s6_export",
                    "--no-hardsub",
                    "--json",
                ])
            self.assertEqual(rc, 1)
            err_json = json.loads(buf.getvalue())
            self.assertFalse(err_json["ok"])
            self.assertEqual(err_json["error_code"], "PIPELINE_SYMLINK_FORBIDDEN")

if __name__ == "__main__":
    unittest.main()
