"""Unit & integration tests for M1-4: Stage 5 Forced Alignment, SmartSub ASS/SRT & CLI `knowflow align`."""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import unittest
from unittest import mock
import wave
from pathlib import Path
from typing import Dict, List, Tuple

from backend.cli.main import main as cli_main
from backend.core.smartsub import (
    escape_ass_text,
    format_ass_time,
    format_srt_time,
    tokenize_atomic_units,
    wrap_atoms_into_lines,
)
from backend.core.span_align import SpanAlignInput, align_chapter_spans
from backend.core.storage import sha256_file
from backend.core.telemetry import CostBudgetExceededError, CostGuard
from backend.providers.asr import (
    AlignerToken,
    AsrError,
    Qwen3ForcedAlignerAdapter,
    SyntheticDevAlignerAdapter,
    scrub_asr_secret,
    validate_asr_endpoint_url,
)
from backend.providers.asr.qwen3_aligner import parse_aligner_response_tokens
from backend.schemas.storyboard import (
    BeatStoryboardSchema,
    ChapterStoryboardSchema,
    EditorialCardPayload,
    StoryboardCompiledArtifact,
)
from backend.schemas.subtitle_style import SubtitleStyleConfig
from backend.schemas.script import ScriptCompiledArtifact
from backend.schemas.timeline import TimelineCompiledArtifact
from backend.stages.s2_script_compiler import compile_script_markdown
from backend.stages.s4_voice import AudioQCResult, ChapterVoiceArtifact, VoiceManifestArtifact
from backend.stages.s5_timeline_compiler import (
    ALIGN_CHECKPOINT_REL,
    TimelineStageError,
    compile_timeline_file,
)


def _mk_url(scheme: str, host: str, path: str = "/align") -> str:
    return f"{scheme}://{host}{path}"


def _write_sine_wav(path: Path, *, duration_ms: int = 2400, sample_rate: int = 48000) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(sample_rate * duration_ms / 1000.0))
    samples = [
        int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        for i in range(n_frames)
    ]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return int(round(n_frames * 1000.0 / sample_rate))


def _build_two_chapter_project(root: Path) -> Tuple[Path, Path, Path]:
    md = (
        "## Chapter [ch01] 开篇\n"
        "### Beat [b01]\n"
        "公元前138年，张骞奉命出使西域大宛，正式开启了贯通东西方的丝绸之路历史进程。\n"
        "### Beat [b02]\n"
        "这一趟跨越千山万水的丝路探险前后历时十三年，为中国带回了极为珍贵的西域见闻。\n"
        "\n"
        "## Chapter [ch02] 数据\n"
        "### Beat [b01]\n"
        "从2020年到2025年，相关历史文献数字化规模翻了近三倍，核心典籍覆盖率超过1/3。\n"
        "### Beat [b02]\n"
        "如今借助GPT-4等大模型辅助标点与考据，学者整理残卷的整体效率提升34.9%。\n"
    )
    compile_res, *_ = compile_script_markdown(md, job_id="job_m1_4_test")
    script = ScriptCompiledArtifact.model_validate(compile_res.artifact)
    script_path = root / "02_script_compiled.json"
    script_path.write_text(
        json.dumps(script.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ch_voices: List[ChapterVoiceArtifact] = []
    for idx, ch in enumerate(script.chapters):
        wav_rel = f"audio/{ch.chapter_id}.wav"
        dur_ms = _write_sine_wav(root / wav_rel, duration_ms=2600 + idx * 400)
        wav_sha = sha256_file(root / wav_rel)
        ch_voices.append(
            ChapterVoiceArtifact(
                chapter_id=ch.chapter_id,
                audio_hash=ch.audio_hash,
                provider="fish_audio",
                model="s1",
                pron_strategy="phoneme",
                voice_fingerprint="a" * 64,
                wav_path=wav_rel,
                wav_sha256=wav_sha,
                duration_ms=dur_ms,
                qc=AudioQCResult(
                    duration_ms=dur_ms,
                    sample_rate_hz=48000,
                    channels=1,
                    peak_dbfs=-3.2,
                    input_i_lufs=-20.0,
                    input_tp_dbtp=-4.0,
                    measured_i_lufs=-18.0,
                    measured_tp_dbtp=-3.0,
                    loudnorm_mode="linear",
                ),
            )
        )
    voice_manifest = VoiceManifestArtifact(
        job_id=script.job_id,
        script_source_sha256=script.source_sha256,
        provider="fish_audio",
        prod_mode=False,
        chapters=ch_voices,
        total_duration_ms=sum(c.duration_ms for c in ch_voices),
    )
    voice_path = root / "04_voice_manifest.json"
    voice_path.write_text(
        json.dumps(voice_manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sb = StoryboardCompiledArtifact(
        job_id=script.job_id,
        source_sha256="b" * 64,
        chapters=[
            ChapterStoryboardSchema(
                chapter_id="ch01",
                visual_hash="c" * 64,
                beats=[
                    BeatStoryboardSchema(
                        chapter_id="ch01",
                        beat_id="b01",
                        primitive_min_dur_ms=2000,
                        payload=EditorialCardPayload(title="张骞出使西域", bullets=["公元前138年启程"]),
                    ),
                    BeatStoryboardSchema(
                        chapter_id="ch01",
                        beat_id="b02",
                        primitive_min_dur_ms=1500,
                        payload=EditorialCardPayload(title="历时十三年", bullets=["打通丝绸之路"]),
                    ),
                ],
            ),
            ChapterStoryboardSchema(
                chapter_id="ch02",
                visual_hash="d" * 64,
                beats=[
                    BeatStoryboardSchema(
                        chapter_id="ch02",
                        beat_id="b01",
                        primitive_min_dur_ms=1500,
                        payload=EditorialCardPayload(title="文献数字化", bullets=["覆盖率超三分之一"]),
                    ),
                    BeatStoryboardSchema(
                        chapter_id="ch02",
                        beat_id="b02",
                        primitive_min_dur_ms=1500,
                        payload=EditorialCardPayload(title="大模型提效", bullets=["效率提升34.9%"]),
                    ),
                ],
            ),
        ],
    )
    sb_path = root / "03_storyboard_compiled.json"
    sb_path.write_text(
        json.dumps(sb.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return script_path, voice_path, sb_path


class TestAsrAdaptersAndSecurity(unittest.TestCase):
    def test_ssrf_endpoint_guard(self) -> None:
        ok_https = _mk_url("https", "align.example.invalid", "/v1/align")
        ok_local = _mk_url("http", "127.0.0.1:8080", "/align")
        self.assertEqual(validate_asr_endpoint_url(ok_https), ok_https)
        self.assertEqual(validate_asr_endpoint_url(ok_local, allow_local_http=True), ok_local)

        bad_cases = [
            "",
            _mk_url("ftp", "align.example.invalid"),
            _mk_url("http", "align.example.invalid"),
            _mk_url("http", "127.0.0.1:8080"),
            _mk_url("https", "user:pass@align.example.invalid"),
            _mk_url("https", "169.254.169.254", "/latest/meta-data"),
            _mk_url("https", "10.0.0.1"),
            _mk_url("https", "[::ffff:127.0.0.1]"),
            _mk_url("https", "2130706433"),
            _mk_url("https", "0x7f000001"),
            _mk_url("https", "metadata.google.internal", "/computeMetadata"),
        ]
        for bad_url in bad_cases:
            with self.assertRaises(AsrError, msg=f"Should reject {bad_url}"):
                validate_asr_endpoint_url(bad_url)

    def test_secret_scrubbing_and_qwen3_retry_and_budget(self) -> None:
        secret = "sk-align-secret-999999"
        self.assertNotIn(secret, scrub_asr_secret(f"Failed auth {secret} here", (secret,)))
        local_url = _mk_url("http", "127.0.0.1:9001", "/align")

        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "ch01.wav"
            _write_sine_wav(wav_p, duration_ms=1500)

            attempts = {"n": 0}

            def flaky_transport(
                url: str, body: bytes, headers: Dict[str, str], timeout_s: float
            ) -> Tuple[int, bytes]:
                attempts["n"] += 1
                self.assertIn("multipart/form-data", headers["Content-Type"])
                self.assertEqual(headers["Authorization"], f"Bearer {secret}")
                if attempts["n"] == 1:
                    return 503, f"upstream error with {secret}".encode("utf-8")
                payload = {
                    "tokens": [
                        {"text": "张", "start_time": 0.10, "end_time": 0.30},
                        {"text": "骞", "start_time": 0.30, "end_time": 0.55},
                    ]
                }
                return 200, json.dumps(payload).encode("utf-8")

            guard = CostGuard(max_cost_usd=1.0)
            adapter = Qwen3ForcedAlignerAdapter(
                api_url=local_url,
                api_key=secret,
                allow_local_http=True,
                cost_guard=guard,
                max_retries=2,
                backoff_s=0.0,
                transport=flaky_transport,
            )
            res = adapter.align_chapter(wav_p, "张骞")
            self.assertEqual(attempts["n"], 2)
            self.assertEqual(len(res.tokens), 2)
            self.assertEqual(res.tokens[0].start_ms, 100)
            self.assertEqual(res.tokens[1].end_ms, 550)
            self.assertGreater(guard.spent_usd, 0.0)

            bad_adapter = Qwen3ForcedAlignerAdapter(
                api_url=local_url,
                api_key=secret,
                allow_local_http=True,
                max_retries=0,
                transport=lambda u, b, h, t: (401, f"invalid key {secret}".encode("utf-8")),
            )
            with self.assertRaises(AsrError) as ctx:
                bad_adapter.align_chapter(wav_p, "张骞")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("[REDACTED]", str(ctx.exception))

            tight_guard = CostGuard(max_cost_usd=0.00001)
            budget_adapter = Qwen3ForcedAlignerAdapter(
                api_url=local_url,
                allow_local_http=True,
                usd_per_min=1.0,
                cost_guard=tight_guard,
                transport=lambda u, b, h, t: (200, b"{}"),
            )
            with self.assertRaises(CostBudgetExceededError):
                budget_adapter.align_chapter(wav_p, "张骞")

    def test_parse_aligner_response_tokens_rejects_malformed(self) -> None:
        toks = parse_aligner_response_tokens(
            {"output": {"words": [{"word": "GPT-4", "start_ms": 100, "end_ms": 350}]}}
        )
        self.assertEqual(toks[0].text, "GPT-4")
        for bad in [{}, {"tokens": []}, {"tokens": [{"text": "a", "start_ms": True, "end_ms": 10}]}]:
            with self.assertRaises(AsrError):
                parse_aligner_response_tokens(bad)

    def test_synthetic_aligner_blocked_in_prod(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "ch01.wav"
            _write_sine_wav(wav_p, duration_ms=1000)
            adapter = SyntheticDevAlignerAdapter()
            with self.assertRaises(AsrError) as ctx:
                adapter.align_chapter(wav_p, "测试文本", prod=True)
            self.assertEqual(ctx.exception.code, "SYNTHETIC_ALIGNER_FORBIDDEN_IN_PROD")


class TestSpanAlignAndSmartSub(unittest.TestCase):
    def test_span_align_cumulative_frames_lnds_and_breathing_tail(self) -> None:
        spans = [
            SpanAlignInput("sp1", "b01", "2025年", "二零二五年"),
            SpanAlignInput("sp2", "b01", "GPT-4", "GPT-4"),
            SpanAlignInput("sp3", "b02", "提效34.9%。", "提效百分之三十四点九。"),
        ]
        raw_tokens = [
            AlignerToken("二", 100, 220),
            AlignerToken("零", 220, 340),
            AlignerToken("二", 340, 460),
            AlignerToken("五", 500, 620),
            AlignerToken("年", 420, 490),
            AlignerToken("GP", 700, 820),
            AlignerToken("T", 820, 920),
            AlignerToken("4", 920, 1050),
            AlignerToken("提", 1200, 1320),
            AlignerToken("效", 1320, 1440),
            AlignerToken("百", 1440, 1560),
            AlignerToken("分", 1560, 1680),
            AlignerToken("之", 1680, 1800),
            AlignerToken("三", 1800, 1920),
            AlignerToken("十", 1920, 2040),
            AlignerToken("四", 2040, 2160),
            AlignerToken("点", 2160, 2280),
            AlignerToken("九", 2280, 2400),
        ]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01", "b02"],
            spans=spans,
            aligner_tokens=raw_tokens,
            chapter_audio_dur_ms=2600,
            chapter_visual_min_dur_ms=3200,
            fps=30,
        )
        self.assertEqual(res.inversion_demotions, 1)
        self.assertEqual(res.chapter_slot_dur_ms, 3200)
        self.assertEqual(res.breathing_tail_ms, 600)
        self.assertEqual(sum(b.slot_dur_ms for b in res.beats), 3200)
        self.assertEqual(sum(b.frame_count for b in res.beats), round(3200 * 30 / 1000))
        self.assertEqual(res.beats[0].breathing_tail_ms, 0)
        self.assertEqual(res.beats[1].breathing_tail_ms, 600)

    def test_smartsub_atomic_wrapping_overflow_and_ass_escaping(self) -> None:
        style = SubtitleStyleConfig(max_chars_per_line=12, max_lines=2)
        atoms = tokenize_atomic_units("借助GPT-4与Qwen3-ForcedAligner-0.6B提效34.9%。")
        self.assertIn("GPT-4", atoms)
        self.assertIn("Qwen3-ForcedAligner-0.6B", atoms)
        lines, overflow = wrap_atoms_into_lines(atoms, max_chars_per_line=style.max_chars_per_line)
        self.assertTrue(overflow)
        self.assertIn("Qwen3-ForcedAligner-0.6B", lines)

        evil = r"你好{\an8\pos(10,10)}\N恶意" + "\nDialogue: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,PWNED"
        escaped = escape_ass_text(evil)
        self.assertNotIn("\n", escaped)
        self.assertNotIn("\r", escaped)
        self.assertIn(r"\{", escaped)
        self.assertIn(r"\}", escaped)
        self.assertNotIn(r"\N", escaped)

        self.assertEqual(format_ass_time(999), "0:00:01.00")
        self.assertEqual(format_ass_time(59999), "0:01:00.00")
        self.assertEqual(format_srt_time(3661005), "01:01:01,005")


class TestStage5TimelineCompilerAndCLI(unittest.TestCase):
    def test_end_to_end_pipeline_breathing_tail_and_full_subtitles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script_path, voice_path, sb_path = _build_two_chapter_project(root)

            artifact = compile_timeline_file(
                script_path,
                voice_manifest_path=voice_path,
                storyboard_compiled_path=sb_path,
                provider_name="synthetic_dev",
                fps=30,
            )
            self.assertIsInstance(artifact, TimelineCompiledArtifact)
            self.assertEqual(len(artifact.chapters), 2)
            ch1 = artifact.chapters[0]
            self.assertEqual(ch1.chapter_audio_dur_ms, 2600)
            self.assertEqual(ch1.chapter_slot_dur_ms, 3500)
            self.assertEqual(ch1.breathing_tail_ms, 900)
            self.assertEqual(ch1.beats[-1].breathing_tail_ms, 900)

            self.assertTrue((root / "05_timeline_compiled.json").is_file())
            self.assertTrue((root / "subtitles" / "ch01.ass").is_file())
            self.assertTrue((root / "subtitles" / "ch01.srt").is_file())
            self.assertTrue((root / "subtitles" / "ch02.ass").is_file())
            self.assertTrue((root / "subtitles" / "full.ass").is_file())
            self.assertTrue((root / "subtitles" / "full.srt").is_file())

            full_ass = (root / "subtitles" / "full.ass").read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1920", full_ass)
            self.assertIn("WrapStyle: 2", full_ass)
            self.assertIn("Dialogue:", full_ass)
            self.assertIn("GPT-4", full_ass)

    def test_incremental_checkpoint_preserves_ch02_on_ch01_edit_and_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script_path, voice_path, sb_path = _build_two_chapter_project(root)
            calls: List[str] = []
            local_url = _mk_url("http", "127.0.0.1:9001", "/align")

            class CountingProvider:
                name = "qwen3_aligner"
                model = "Qwen/Qwen3-ForcedAligner-0.6B"
                api_url = local_url
                allow_local_http = True

                def __init__(self) -> None:
                    self._inner = SyntheticDevAlignerAdapter()

                def align_chapter(self, wav_path: Path, align_ref_text: str, *, language: str = "zh", prod: bool = False):
                    ch_id = wav_path.stem
                    calls.append(ch_id)
                    res = self._inner.align_chapter(wav_path, align_ref_text, language=language, prod=False)
                    return type(res)(
                        provider=self.name,
                        model=self.model,
                        tokens=res.tokens,
                        cost_usd=0.001,
                        warnings=[],
                    )

            prov = CountingProvider()
            compile_timeline_file(
                script_path,
                voice_manifest_path=voice_path,
                storyboard_compiled_path=sb_path,
                provider_override=prov,
            )
            self.assertEqual(calls, ["ch01", "ch02"])

            calls.clear()
            compile_timeline_file(
                script_path,
                voice_manifest_path=voice_path,
                storyboard_compiled_path=sb_path,
                provider_override=prov,
            )
            self.assertEqual(calls, [])

            raw_voice = json.loads(voice_path.read_text(encoding="utf-8"))
            new_dur = _write_sine_wav(root / "audio" / "ch01.wav", duration_ms=2750)
            new_sha = sha256_file(root / "audio" / "ch01.wav")
            raw_voice["chapters"][0]["wav_sha256"] = new_sha
            raw_voice["chapters"][0]["duration_ms"] = new_dur
            raw_voice["chapters"][0]["qc"]["duration_ms"] = new_dur
            raw_voice["total_duration_ms"] = sum(c["duration_ms"] for c in raw_voice["chapters"])
            voice_path.write_text(json.dumps(raw_voice, ensure_ascii=False, indent=2), encoding="utf-8")

            calls.clear()
            compile_timeline_file(
                script_path,
                voice_manifest_path=voice_path,
                storyboard_compiled_path=sb_path,
                provider_override=prov,
            )
            self.assertEqual(calls, ["ch01"])
            cp_data = json.loads((root / ALIGN_CHECKPOINT_REL).read_text(encoding="utf-8"))
            self.assertIn("ch01", cp_data["chapters"])
            self.assertIn("ch02", cp_data["chapters"])

    def test_zero_side_effect_preflight_and_symlink_and_strict_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script_path, voice_path, _ = _build_two_chapter_project(root)

            with self.assertRaises(AsrError) as ctx:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    provider_name="synthetic_dev",
                    prod=True,
                )
            self.assertEqual(ctx.exception.code, "SYNTHETIC_ALIGNER_FORBIDDEN_IN_PROD")
            self.assertFalse((root / "subtitles").exists())

            (root / "audio" / "ch01.wav").write_bytes(b"RIFF" + b"\x00" * 100)
            with self.assertRaises(TimelineStageError) as ctx2:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    provider_name="synthetic_dev",
                )
            self.assertEqual(ctx2.exception.code, "ALIGN_WAV_SHA256_MISMATCH")
            self.assertFalse((root / "subtitles").exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "proj"
            outside = Path(td) / "outside"
            outside.mkdir()
            root.mkdir()
            script_path, voice_path, _ = _build_two_chapter_project(root)
            os.symlink(outside, root / "subtitles")
            with self.assertRaises(TimelineStageError) as ctx3:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    provider_name="synthetic_dev",
                )
            self.assertEqual(ctx3.exception.code, "SUBTITLE_DIR_SYMLINK_ESCAPE")
            self.assertEqual(list(outside.iterdir()), [])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script_path, voice_path, _ = _build_two_chapter_project(root)
            local_url = _mk_url("http", "127.0.0.1:9001", "/align")

            class DegradedProvider:
                name = "qwen3_aligner"
                model = "Qwen/Qwen3-ForcedAligner-0.6B"
                api_url = local_url
                allow_local_http = True

                def align_chapter(self, wav_path: Path, align_ref_text: str, *, language: str = "zh", prod: bool = False):
                    from backend.providers.asr.base import AlignerResult

                    return AlignerResult(
                        provider=self.name,
                        model=self.model,
                        tokens=[AlignerToken("错", 100, 300)],
                        cost_usd=0.0,
                        warnings=[],
                    )

            with self.assertRaises(TimelineStageError) as ctx4:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    provider_override=DegradedProvider(),
                    strict_align=True,
                )
            self.assertEqual(ctx4.exception.code, "ALIGNMENT_DEGRADED")

            with self.assertRaises(TimelineStageError) as ctx5:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    provider_override=DegradedProvider(),
                    prod=True,
                )
            self.assertEqual(ctx5.exception.code, "ALIGNMENT_DEGRADED_SEVERE")

    def test_cli_align_command(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script_path, _, _ = _build_two_chapter_project(root)
            rc = cli_main(["align", str(script_path), "--provider", "synthetic_dev", "--fps", "30"])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "05_timeline_compiled.json").is_file())
            self.assertTrue((root / "subtitles" / "full.ass").is_file())

            rc_fail = cli_main(
                ["align", str(script_path), "--provider", "synthetic_dev", "--prod"]
            )
            self.assertEqual(rc_fail, 1)


    def test_11_audit_regressions_ssrf_overflow_fps_and_checkpoint_job_id(self) -> None:
        # 1) SSRF dotted-octal / shorthand IPv4 blocked even when DNS fails open
        with mock.patch("socket.getaddrinfo", side_effect=OSError("DNS offline")):
            for host in ("0177.0.0.1", "127.1", "127.0.1", "0x7f.0.0.1", "100.64.0.1", "100.100.100.200"):
                with self.assertRaises(AsrError) as ctx:
                    validate_asr_endpoint_url(_mk_url("https", host, "/align"), allow_local_http=False)
                self.assertEqual(ctx.exception.code, "ASR_SSRF_BLOCKED")

        # 2) Huge finite second/ms timestamps raise AsrError instead of OverflowError
        for payload in (
            {"tokens": [{"text": "a", "start_time": 1e308, "end_time": 1e308}]},
            {"tokens": [{"text": "a", "start_ms": 1e15, "end_ms": 1e15}]},
        ):
            with self.assertRaises(AsrError) as ctx:
                parse_aligner_response_tokens(payload)
            self.assertEqual(ctx.exception.code, "ASR_RESPONSE_INVALID")

        # 3) align_chapter_spans rejects float and bool fps
        for bad_fps in (24.5, True, False):
            with self.assertRaises(ValueError):
                align_chapter_spans(
                    chapter_id="ch01",
                    beat_order=["b01"],
                    spans=[SpanAlignInput("s1", "b01", "你好", "你好")],
                    aligner_tokens=[AlignerToken("你", 0, 100), AlignerToken("好", 100, 200)],
                    chapter_audio_dur_ms=500,
                    fps=bad_fps,  # type: ignore[arg-type]
                )

        # 4) Checkpoint with mismatched job_id is ignored
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            cp = proj / "subtitles" / ".align_checkpoint.json"
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps({"job_id": "other_job", "chapters": {}}), encoding="utf-8")
            from backend.stages.s5_timeline_compiler import _load_checkpoint_entries
            loaded = _load_checkpoint_entries(cp, project_dir=proj, expected_job_id="job_1")
            self.assertEqual(loaded, {})

    def test_12_http_hardening_and_smartsub_signed_temp_and_zero_ms_fallback(self) -> None:
        from backend.core.smartsub import build_chapter_smartsubs
        from backend.core.span_align import AlignedSpan, BeatTimelineSlot
        from backend.providers.asr.base import AsrNoRedirectHandler
        from backend.providers.asr.qwen3_aligner import MAX_RESPONSE_JSON_BYTES, _default_http_transport

        # 1a) AsrNoRedirectHandler blocks 3xx redirects without retrying
        handler = AsrNoRedirectHandler()
        with self.assertRaises(AsrError) as ctx:
            handler.redirect_request(None, None, 302, "Found", {}, _mk_url("http", "127.0.0.1", "/secret"))
        self.assertEqual(ctx.exception.code, "ASR_REDIRECT_BLOCKED")

        # 1b) Non-retryable ASR_REDIRECT_BLOCKED fails immediately on attempt 1
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "ch01.wav"
            _write_sine_wav(wav_p, duration_ms=1000)
            calls = {"n": 0}
            def _redir_transport(url, body, headers, timeout_s):
                calls["n"] += 1
                raise AsrError("ASR_REDIRECT_BLOCKED", "HTTP 302 redirect blocked")
            adapter = Qwen3ForcedAlignerAdapter(
                api_url=_mk_url("https", "align.example.com", "/align"),
                max_retries=2,
                backoff_s=0.0,
                transport=_redir_transport,
            )
            with self.assertRaises(AsrError) as ctx:
                adapter.align_chapter(wav_p, "你好")
            self.assertEqual(ctx.exception.code, "ASR_REDIRECT_BLOCKED")
            self.assertEqual(calls["n"], 1)

            # 1c) Response body exceeding MAX_RESPONSE_JSON_BYTES raises ASR_RESPONSE_TOO_LARGE
            def _huge_transport(url, body, headers, timeout_s):
                return 200, {}, b"x" * (MAX_RESPONSE_JSON_BYTES + 1)
            adapter_huge = Qwen3ForcedAlignerAdapter(
                api_url=_mk_url("https", "align.example.com", "/align"),
                max_retries=1,
                backoff_s=0.0,
                transport=_huge_transport,
            )
            with self.assertRaises(AsrError) as ctx:
                adapter_huge.align_chapter(wav_p, "你好")
            self.assertEqual(ctx.exception.code, "ASR_RESPONSE_TOO_LARGE")

            # 1d) _default_http_transport fails closed on DNS error (resolve_dns=True)
            with mock.patch("socket.getaddrinfo", side_effect=OSError("DNS failure")):
                with self.assertRaises(AsrError) as ctx:
                    _default_http_transport(
                        _mk_url("https", "align.example.com", "/align"), b"body", {}, 5.0
                    )
                self.assertEqual(ctx.exception.code, "ASR_DNS_FAILED")

            # 1e) 429 Retry-After header is honored via sleep_fn
            sleeps = []
            attempt_n = {"n": 0}
            def _retry_after_transport(url, body, headers, timeout_s):
                attempt_n["n"] += 1
                if attempt_n["n"] == 1:
                    return 429, {"retry-after": "45"}, b"rate limited"
                return 200, {}, json.dumps({"tokens": [{"text": "你", "start_ms": 0, "end_ms": 200}]}).encode("utf-8")
            adapter_ra = Qwen3ForcedAlignerAdapter(
                api_url=_mk_url("https", "align.example.com", "/align"),
                max_retries=2,
                backoff_s=0.5,
                transport=_retry_after_transport,
                sleep_fn=sleeps.append,
            )
            res = adapter_ra.align_chapter(wav_p, "你")
            self.assertEqual(len(res.tokens), 1)
            self.assertEqual(sleeps, [45.0])

        # 2) SmartSub keeps signed numbers and temperature units indivisible (-10℃, -5.5%, +3.2°)
        atoms = tokenize_atomic_units("今天气温骤降至-10℃且增长-5.5%左右")
        self.assertIn("-10℃", atoms)
        self.assertIn("-5.5%", atoms)
        lines, overflow = wrap_atoms_into_lines(atoms, max_chars_per_line=8)
        self.assertFalse(overflow)
        self.assertEqual(lines, ["今天气温骤降至", "-10℃且增长", "-5.5%左右"])
        self.assertIn("+3.2°", tokenize_atomic_units("偏角+3.2°与-3.5℉"))
        self.assertIn("-3.5℉", tokenize_atomic_units("偏角+3.2°与-3.5℉"))
        self.assertIn("2025-01-01", tokenize_atomic_units("发布日期2025-01-01节点A-B完成"))

        # 3) Degenerate 0ms spoken window falls back to beat visual slot [slot_start_ms, slot_end_ms]
        beats = [
            BeatTimelineSlot(
                beat_id="b01", min_start_ms=0, max_end_ms=3000,
                slot_start_ms=0, slot_end_ms=3000, slot_dur_ms=3000,
                start_frame=0, end_frame=90, frame_count=90,
            ),
            BeatTimelineSlot(
                beat_id="b02", min_start_ms=3000, max_end_ms=3000,
                slot_start_ms=3000, slot_end_ms=3500, slot_dur_ms=500,
                start_frame=90, end_frame=105, frame_count=15,
            ),
        ]
        spans = [
            AlignedSpan("s1", "b01", "第一句。", "第一句", 0, 3000, 3, 0),
            AlignedSpan("s2", "b02", "第二句。", "第二句", 3000, 3000, 3, 3),
        ]
        cues, _, _ = build_chapter_smartsubs(
            beats=beats, aligned_spans=spans, style=SubtitleStyleConfig(), chapter_slot_dur_ms=3500
        )
        b02_cues = [c for c in cues if c.beat_id == "b02"]
        self.assertEqual(len(b02_cues), 1)
        self.assertEqual((b02_cues[0].start_ms, b02_cues[0].end_ms), (3000, 3500))

    def test_13_smartsub_range_compound_nested_punct_prod_edge_tts_init_and_style_cache(self) -> None:
        # 1a) Year range with unit must not backtrack-split digits
        atoms_yr = tokenize_atomic_units("这是2020-2025年数据增长")
        self.assertIn("2020-2025年", atoms_yr)
        lines_yr, ov_yr = wrap_atoms_into_lines(atoms_yr, max_chars_per_line=8)
        self.assertTrue(ov_yr)
        self.assertEqual(lines_yr, ["这是", "2020-2025年", "数据增长"])

        # 1b) Compound multi-char units stay intact (万元, 亿元, m², km²)
        self.assertIn("100.5万元", tokenize_atomic_units("总计达到100.5万元整"))
        self.assertIn("3.2亿元", tokenize_atomic_units("营收3.2亿元左右"))
        self.assertIn("120m²", tokenize_atomic_units("面积120m²或3.5km²"))
        self.assertIn("3.5km²", tokenize_atomic_units("面积120m²或3.5km²"))
        self.assertIn("4K", tokenize_atomic_units("支持4K超清"))

        # 1c) Nested consecutive opening punctuation folds completely onto first content atom
        atoms_nest = tokenize_atomic_units("引用（《史记》）原文")
        self.assertIn("（《史", atoms_nest)
        lines_nest, _ = wrap_atoms_into_lines(atoms_nest, max_chars_per_line=4)
        self.assertFalse(any(ln.endswith(("（", "《")) for ln in lines_nest))

        # 2) Qwen3ForcedAlignerAdapter.__init__ rejects inf/nan/bool and caps max_retries at 5
        for kwargs in (
            {"usd_per_min": float("inf")},
            {"usd_per_min": float("nan")},
            {"usd_per_min": True},
            {"timeout_s": float("inf")},
            {"timeout_s": 0.0},
            {"timeout_s": False},
            {"backoff_s": float("nan")},
            {"max_retries": True},
            {"max_retries": -1},
        ):
            with self.assertRaises(ValueError):
                Qwen3ForcedAlignerAdapter(**kwargs)  # type: ignore[arg-type]
        capped = Qwen3ForcedAlignerAdapter(max_retries=99)
        self.assertEqual(capped.max_retries, 5)

        # 3) --prod blocks upstream edge_tts voice manifest with zero side effects
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            script_path, voice_path, _ = _build_two_chapter_project(proj)
            vm_raw = json.loads(voice_path.read_text(encoding="utf-8"))
            vm_raw["provider"] = "edge_tts"
            vm_raw["chapters"][0]["provider"] = "edge_tts"
            voice_path.write_text(json.dumps(vm_raw, ensure_ascii=False), encoding="utf-8")

            class _ProdFakeProvider:
                name = "qwen3_aligner"
                model = "test-model"
                api_url = _mk_url("https", "align.example.com", "/align")
                allow_local_http = False
                def align_chapter(self, *args, **kwargs):
                    raise AssertionError("ASR must not be called when edge_tts is blocked in --prod")

            with self.assertRaises(TimelineStageError) as ctx:
                compile_timeline_file(
                    script_path,
                    voice_manifest_path=voice_path,
                    prod=True,
                    provider_override=_ProdFakeProvider(),
                )
            self.assertEqual(ctx.exception.code, "EDGE_TTS_VOICE_FORBIDDEN_IN_PROD")
            self.assertFalse((proj / "subtitles").exists())

        # 4) Changing subtitle_style reuses ASR alignment cache (0 extra ASR calls) and rewrites .ass/.srt
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            script_path, voice_path, _ = _build_two_chapter_project(proj)
            calls = {"n": 0}
            inner = SyntheticDevAlignerAdapter()

            class _CountingAligner:
                name = "synthetic_dev"
                model = "synthetic-dev"
                def align_chapter(self, wav_path, align_ref_text, *, language="zh", prod=False):
                    calls["n"] += 1
                    return inner.align_chapter(wav_path, align_ref_text, language=language, prod=prod)

            counter = _CountingAligner()
            style1 = proj / "style1.json"
            style1.write_text(json.dumps({"font_size_px": 48, "max_chars_per_line": 16}), encoding="utf-8")
            compile_timeline_file(
                script_path, voice_manifest_path=voice_path, subtitle_style_path=style1, provider_override=counter
            )
            self.assertEqual(calls["n"], 2)
            ass1 = (proj / "subtitles" / "ch01.ass").read_text(encoding="utf-8")
            self.assertIn(",48,", ass1)

            style2 = proj / "style2.json"
            style2.write_text(json.dumps({"font_size_px": 64, "max_chars_per_line": 8}), encoding="utf-8")
            compile_timeline_file(
                script_path, voice_manifest_path=voice_path, subtitle_style_path=style2, provider_override=counter
            )
            self.assertEqual(calls["n"], 2)  # Zero extra ASR calls!
            ass2 = (proj / "subtitles" / "ch01.ass").read_text(encoding="utf-8")
            self.assertIn(",64,", ass2)

if __name__ == "__main__":
    unittest.main()
