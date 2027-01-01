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


if __name__ == "__main__":
    unittest.main()
