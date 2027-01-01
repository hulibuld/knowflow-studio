"""Unit & integration tests for M1-3 (Stage 4 Voice/TTS/Consent/Loudnorm) + M0/M1 asset-pack, registry & layout-diversity backfill."""

from __future__ import annotations

import io
import json
import math
import shutil
import struct
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from backend.cli.main import build_parser, main as cli_main
from backend.core.asset_pack import (
    AssetPackError,
    import_asset_pack_zip,
    load_visual_registry,
    search_visual_registry,
)
from backend.core.storage import sha256_bytes, sha256_file
from backend.core.telemetry import CostBudgetExceededError, CostGuard
from backend.providers.tts import (
    EdgeTtsAdapter,
    FishAudioAdapter,
    TtsError,
    build_chapter_tts_text,
    validate_tts_endpoint_url,
)
from backend.schemas.common import AssetManifest
from backend.schemas.script import ScriptCompiledArtifact
from backend.stages.s2_script_compiler import compile_script_markdown
from backend.stages.s3_storyboard_compiler import (
    StoryboardCompileError,
    compile_storyboard_yaml,
    validate_layout_diversity,
)
from backend.stages.s4_voice import (
    AudioQCResult,
    VoiceStageError,
    pre_equalize_chapter_audio,
    synthesize_voice_stage,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _make_sine_wav_bytes(
    *,
    duration_s: float = 1.5,
    sample_rate: int = 24000,
    freq_hz: float = 220.0,
    amplitude: float = 0.25,
) -> bytes:
    """Generate a synthetic PCM-16 mono WAV with speech-like amplitude modulation."""
    n_frames = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            t = i / float(sample_rate)
            # Modulate amplitude slightly so loudness estimator has realistic dynamic envelope
            env = 0.6 + 0.4 * math.sin(2.0 * math.pi * 3.0 * t)
            sample = amplitude * env * math.sin(2.0 * math.pi * freq_hz * t)
            val = max(-32767, min(32767, int(sample * 32767.0)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_silent_wav_bytes(*, duration_s: float = 1.0, sample_rate: int = 24000) -> bytes:
    n_frames = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _compile_sample_script() -> Any:
    md = (
        "# 测试科普视频\n\n"
        "## Chapter [ch01] 引言\n"
        "### Beat [b01]\n2026年重庆经济增长了12.5%，这个数字非常亮眼。\n\n"
        "### Beat [b02]\n我们使用{{pron:银行|yin2 hang2}}级加密标准来保障数据安全。\n"
    )
    res = compile_script_markdown(md, job_id="job_m13_test")[0].artifact
    return res if isinstance(res, ScriptCompiledArtifact) else ScriptCompiledArtifact.model_validate(res)


def _fake_pre_equalize(
    raw_audio_bytes: bytes,
    output_wav_path: Path,
    **_: Any,
) -> AudioQCResult:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    output_wav_path.write_bytes(raw_audio_bytes)
    return AudioQCResult(
        duration_ms=1500,
        sample_rate_hz=48000,
        channels=1,
        peak_dbfs=-3.2,
        input_i_lufs=-20.5,
        input_tp_dbtp=-4.1,
        measured_i_lufs=-18.0,
        measured_tp_dbtp=-3.0,
        loudnorm_mode="linear",
        warnings=[],
    )


class TestM13VoiceProvidersAndStage4(unittest.TestCase):
    def test_strict_spoken_only_and_phoneme_vs_homophone(self) -> None:
        script = _compile_sample_script()
        ch = script.chapters[0]

        phoneme_text, p_warn = build_chapter_tts_text(ch, pron_strategy="phoneme")
        self.assertEqual(p_warn, [])
        # Display symbols must NEVER leak into TTS spoken text
        self.assertNotIn("2026", phoneme_text)
        self.assertNotIn("12.5%", phoneme_text)
        self.assertNotIn("{{say:", phoneme_text)
        # S0-1 per-syllable phoneme tags must be emitted
        self.assertIn("<|phoneme_start|>yin2<|phoneme_end|>", phoneme_text)
        self.assertIn("<|phoneme_start|>hang2<|phoneme_end|>", phoneme_text)

        # None strategy (used by EdgeTtsAdapter) emits DEV_POLYPHONE_BYPASSED
        none_text, n_warn = build_chapter_tts_text(ch, pron_strategy="none")
        self.assertNotIn("<|phoneme_start|>", none_text)
        self.assertNotIn("12.5%", none_text)
        self.assertTrue(any("DEV_POLYPHONE_BYPASSED" in w for w in n_warn))

        # Homophone strategy uses homophone_fallback when available
        # Inject a known homophone_fallback on the inline override span to verify replacement
        for span in ch.beats[1].spans:
            if span.pron_override is not None:
                span.pron_override.homophone_fallback = "银航"
        homo_text, _ = build_chapter_tts_text(ch, pron_strategy="homophone")
        self.assertIn("银航", homo_text)
        self.assertNotIn("<|phoneme_start|>", homo_text)

    def test_ssrf_endpoint_validation(self) -> None:
        self.assertEqual(
            validate_tts_endpoint_url("https://api.fish.audio/v1/tts"),
            "https://api.fish.audio/v1/tts",
        )
        blocked_urls = [
            "http://api.fish.audio/v1/tts",
            "https://127.0.0.1/v1/tts",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/v1/tts",
            "https://192.168.1.1/v1/tts",
            "https://[::1]/v1/tts",
            "https://[::ffff:127.0.0.1]/v1/tts",
            "https://0x7f000001/v1/tts",
            "https://2130706433/v1/tts",
            "https://user:pass@api.fish.audio/v1/tts",
            "https://localhost/v1/tts",
            "https://metadata.google.internal/computeMetadata",
            "file:///etc/passwd",
        ]
        for bad in blocked_urls:
            with self.subTest(url=bad):
                with self.assertRaises(TtsError):
                    validate_tts_endpoint_url(bad)

        # Local HTTP allowed ONLY when allow_local_http=True AND host is loopback
        self.assertEqual(
            validate_tts_endpoint_url("http://127.0.0.1:8080/tts", allow_local_http=True),
            "http://127.0.0.1:8080/tts",
        )
        with self.assertRaises(TtsError):
            validate_tts_endpoint_url("http://192.168.1.10:8080/tts", allow_local_http=True)

    def test_fish_audio_adapter_cost_guard_and_scrubber(self) -> None:
        script = _compile_sample_script()
        ch = script.chapters[0]
        wav = _make_sine_wav_bytes(duration_s=0.5)
        seen_payloads: List[Dict[str, Any]] = []

        def ok_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            seen_payloads.append(json.loads(body.decode("utf-8")))
            return 200, wav

        guard = CostGuard(max_cost_usd=1.0)
        adapter = FishAudioAdapter(
            api_key="fish_secret_key_999999",
            cost_guard=guard,
            transport_fn=ok_transport,
        )
        res = adapter.synthesize_chapter(ch, voice_id="voice_abc123", prod=True)
        self.assertEqual(res.provider, "fish_audio")
        self.assertEqual(res.audio_bytes, wav)
        self.assertGreater(guard.spent_usd, 0.0)
        self.assertEqual(len(seen_payloads), 1)
        self.assertNotIn("12.5%", seen_payloads[0]["text"])
        self.assertIn("<|phoneme_start|>yin2<|phoneme_end|>", seen_payloads[0]["text"])

        # Pre-call budget interception when max_cost_usd=0.0
        zero_guard = CostGuard(max_cost_usd=0.0)
        blocked_adapter = FishAudioAdapter(
            api_key="fish_secret_key_999999",
            cost_guard=zero_guard,
            transport_fn=ok_transport,
        )
        with self.assertRaises(CostBudgetExceededError):
            blocked_adapter.synthesize_chapter(ch, voice_id="voice_abc123")

        # HTTP error scrubs api_key and voice_id
        def err_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            return 401, b"Invalid fish_secret_key_999999 for voice_abc123"

        err_adapter = FishAudioAdapter(
            api_key="fish_secret_key_999999",
            transport_fn=err_transport,
            max_retries=0,
        )
        with self.assertRaises(TtsError) as ctx:
            err_adapter.synthesize_chapter(ch, voice_id="voice_abc123")
        self.assertNotIn("fish_secret_key_999999", str(ctx.exception))
        self.assertNotIn("voice_abc123", str(ctx.exception))

    def test_edge_tts_dev_only_and_polyphone_bypass_warning(self) -> None:
        script = _compile_sample_script()
        ch = script.chapters[0]
        wav = _make_sine_wav_bytes(duration_s=0.5)

        edge = EdgeTtsAdapter(synth_fn=lambda text, vid, rate: wav)
        with self.assertRaises(TtsError) as ctx:
            edge.synthesize_chapter(ch, voice_id="zh-CN-XiaoxiaoNeural", prod=True)
        self.assertEqual(ctx.exception.code, "EDGE_TTS_FORBIDDEN_IN_PROD")

        res = edge.synthesize_chapter(ch, voice_id="zh-CN-XiaoxiaoNeural", prod=False)
        self.assertEqual(res.provider, "edge_tts")
        self.assertEqual(res.cost_usd, 0.0)
        self.assertTrue(any("DEV_POLYPHONE_BYPASSED" in w for w in res.warnings))
        self.assertNotIn("12.5%", res.synthesized_text)

    def test_voice_consent_gate_and_incremental_cache(self) -> None:
        script = _compile_sample_script()
        wav = _make_sine_wav_bytes(duration_s=1.0)
        call_count = {"n": 0}

        def counting_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            call_count["n"] += 1
            return 200, wav

        provider = FishAudioAdapter(api_key="fish_test_key_123456", transport_fn=counting_transport)

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            proof_file = proj / "consent_signed.pdf"
            proof_file.write_bytes(b"%PDF-1.4 mock signed voice consent")

            # Custom voice WITHOUT --confirm-voice-consent MUST fail fast
            with self.assertRaises(VoiceStageError) as ctx:
                synthesize_voice_stage(
                    script,
                    project_dir=proj,
                    provider=provider,
                    voice_id="custom_voice_01",
                    custom_voice=True,
                    confirm_voice_consent=False,
                    pre_equalize_fn=_fake_pre_equalize,
                )
            self.assertEqual(ctx.exception.code, "VOICE_CONSENT_REQUIRED")
            self.assertEqual(call_count["n"], 0)

            # With --confirm-voice-consent -> persists VoiceConsentRecord in BOTH manifests
            manifest = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="custom_voice_01",
                custom_voice=True,
                confirm_voice_consent=True,
                voice_speaker="Alice Zhang",
                consent_proof_path=proof_file,
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(call_count["n"], 1)
            self.assertIsNotNone(manifest.voice_consent)
            assert manifest.voice_consent is not None
            self.assertEqual(manifest.voice_consent.speaker, "Alice Zhang")
            self.assertEqual(manifest.voice_consent.proof_ref_sha256, sha256_file(proof_file))

            # Verify persisted asset_manifest.json
            am_raw = json.loads((proj / "asset_manifest.json").read_text(encoding="utf-8"))
            am = AssetManifest.model_validate(am_raw)
            self.assertIsNotNone(am.voice_consent)
            assert am.voice_consent is not None
            self.assertEqual(am.voice_consent.voice_id, "custom_voice_01")
            self.assertEqual(am.voice_consent.proof_ref_sha256, sha256_file(proof_file))

            # Second run with identical audio_hash -> cache hit (0 extra TTS calls)
            manifest2 = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="custom_voice_01",
                custom_voice=True,
                confirm_voice_consent=True,
                voice_speaker="Alice Zhang",
                consent_proof_path=proof_file,
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(call_count["n"], 1)
            self.assertTrue(manifest2.chapters[0].cache_hit)

            # Tamper WAV on disk -> cache miss -> re-synthesizes
            wav_on_disk = proj / manifest2.chapters[0].wav_path
            wav_on_disk.write_bytes(b"tampered")
            manifest3 = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="custom_voice_01",
                custom_voice=True,
                confirm_voice_consent=True,
                voice_speaker="Alice Zhang",
                consent_proof_path=proof_file,
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(call_count["n"], 2)
            self.assertFalse(manifest3.chapters[0].cache_hit)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg not available in PATH")
    def test_real_ffmpeg_two_pass_loudnorm_and_silence_rejection(self) -> None:
        sine_wav = _make_sine_wav_bytes(duration_s=1.5, amplitude=0.35)
        silent_wav = _make_silent_wav_bytes(duration_s=1.0)

        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "ch01.wav"
            qc = pre_equalize_chapter_audio(sine_wav, out_wav)
            self.assertTrue(out_wav.is_file())
            self.assertEqual(qc.sample_rate_hz, 48000)
            self.assertEqual(qc.channels, 1)
            self.assertGreaterEqual(qc.duration_ms, 1400)
            self.assertLessEqual(abs(qc.measured_i_lufs - (-18.0)), 2.5)
            self.assertLessEqual(qc.measured_tp_dbtp, -2.5)

            # All-zero silence MUST fail closed with AUDIO_QC_SILENT (no -inf crash)
            with self.assertRaises(VoiceStageError) as ctx:
                pre_equalize_chapter_audio(silent_wav, Path(td) / "silent.wav")
            self.assertEqual(ctx.exception.code, "AUDIO_QC_SILENT")

            # Corrupt bytes MUST fail closed
            with self.assertRaises(VoiceStageError) as ctx2:
                pre_equalize_chapter_audio(b"not a valid wav file", Path(td) / "corrupt.wav")
            self.assertEqual(ctx2.exception.code, "FFMPEG_PASS1_FAILED")

    def test_strict_linear_invalidates_dynamic_cached_chapter(self) -> None:
        script = _compile_sample_script()
        wav = _make_sine_wav_bytes(duration_s=1.0)
        calls = {"n": 0}

        def counting_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            calls["n"] += 1
            return 200, wav

        def dynamic_eq(
            raw_audio_bytes: bytes,
            output_wav_path: Path,
            *,
            strict_linear: bool = False,
            **_: Any,
        ) -> AudioQCResult:
            if strict_linear:
                raise VoiceStageError("LOUDNORM_DYNAMIC_FALLBACK", "dynamic fallback blocked")
            output_wav_path.parent.mkdir(parents=True, exist_ok=True)
            output_wav_path.write_bytes(raw_audio_bytes)
            return AudioQCResult(
                duration_ms=1500,
                sample_rate_hz=48000,
                channels=1,
                peak_dbfs=-3.2,
                input_i_lufs=-20.5,
                input_tp_dbtp=-4.1,
                measured_i_lufs=-18.0,
                measured_tp_dbtp=-3.0,
                loudnorm_mode="dynamic",
                warnings=["LOUDNORM_DYNAMIC_FALLBACK_WARN: fallback"],
            )

        provider = FishAudioAdapter(api_key="fish_test_key_123456", transport_fn=counting_transport)
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            m1 = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="v1",
                strict_linear=False,
                pre_equalize_fn=dynamic_eq,
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(m1.chapters[0].qc.loudnorm_mode, "dynamic")

            # Re-running with strict_linear=True MUST bypass dynamic cache and hit strict_linear gate
            with self.assertRaises(VoiceStageError) as ctx:
                synthesize_voice_stage(
                    script,
                    project_dir=proj,
                    provider=provider,
                    voice_id="v1",
                    strict_linear=True,
                    pre_equalize_fn=dynamic_eq,
                )
            self.assertEqual(ctx.exception.code, "LOUDNORM_DYNAMIC_FALLBACK")
            self.assertEqual(calls["n"], 2)

            # Once equalizer produces linear mode, strict_linear=True succeeds and updates cache
            m3 = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="v1",
                strict_linear=True,
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(calls["n"], 3)
            self.assertEqual(m3.chapters[0].qc.loudnorm_mode, "linear")

            # Subsequent strict_linear=True run hits linear cache
            m4 = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="v1",
                strict_linear=True,
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(calls["n"], 3)
            self.assertTrue(m4.chapters[0].cache_hit)

    def test_invalid_preflight_params_do_not_pollute_asset_manifest(self) -> None:
        script = _compile_sample_script()
        wav = _make_sine_wav_bytes(duration_s=0.5)
        fake_proof_sha = "a" * 64

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Scenario A: nonexistent --ref-audio with --consent-proof-sha256
            proj_a = td_path / "proj_a"
            fish = FishAudioAdapter(
                api_key="fish_test_key_123456",
                transport_fn=lambda *a, **kw: (200, wav),
            )
            with self.assertRaises(VoiceStageError) as ctx_a:
                synthesize_voice_stage(
                    script,
                    project_dir=proj_a,
                    provider=fish,
                    voice_id="v_clone",
                    ref_audio_path=td_path / "nonexistent_ref.wav",
                    confirm_voice_consent=True,
                    voice_speaker="Bob",
                    consent_proof_sha256=fake_proof_sha,
                    pre_equalize_fn=_fake_pre_equalize,
                )
            self.assertEqual(ctx_a.exception.code, "TTS_REF_AUDIO_MISSING")
            self.assertFalse((proj_a / "asset_manifest.json").exists())

            # Scenario B: edge_tts + --ref-audio must fail before touching asset_manifest.json or assets/
            proj_b = td_path / "proj_b"
            ext_ref = td_path / "external_speaker.wav"
            ext_ref.write_bytes(wav)
            edge = EdgeTtsAdapter(synth_fn=lambda text, vid, rate: wav)
            with self.assertRaises(TtsError) as ctx_b:
                synthesize_voice_stage(
                    script,
                    project_dir=proj_b,
                    provider=edge,
                    voice_id="zh-CN-XiaoxiaoNeural",
                    ref_audio_path=ext_ref,
                    confirm_voice_consent=True,
                    voice_speaker="Bob",
                    consent_proof_sha256=fake_proof_sha,
                    pre_equalize_fn=_fake_pre_equalize,
                )
            self.assertEqual(ctx_b.exception.code, "EDGE_TTS_NO_VOICE_CLONING")
            self.assertFalse((proj_b / "asset_manifest.json").exists())
            self.assertFalse((proj_b / "assets").exists())

    def test_per_chapter_checkpoint_resumes_with_zero_rebilling(self) -> None:
        md = (
            "# 三章断点续跑测试\n\n"
            "## Chapter [ch01] 第一章\n### Beat [b01]\n第一章正文内容足够长，用来完整测试增量断点续跑与缓存复用。\n\n"
            "## Chapter [ch02] 第二章\n### Beat [b01]\n第二章正文内容足够长，用来严格验证中途失败后的零重复扣费。\n\n"
            "## Chapter [ch03] 第三章\n### Beat [b01]\n第三章正文内容足够长，第一次运行主动模拟服务端的网络中断。\n"
        )
        res = compile_script_markdown(md, job_id="job_ckpt_test")[0].artifact
        script = res if isinstance(res, ScriptCompiledArtifact) else ScriptCompiledArtifact.model_validate(res)
        wav = _make_sine_wav_bytes(duration_s=0.6)

        calls = {"n": 0, "fail_third": True}

        def flaky_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            calls["n"] += 1
            if calls["fail_third"] and calls["n"] == 3:
                return 503, b"Service temporarily unavailable"
            return 200, wav

        provider = FishAudioAdapter(
            api_key="fish_test_key_123456",
            transport_fn=flaky_transport,
            max_retries=0,
        )

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            # First run fails on ch03 after ch01 and ch02 succeeded
            with self.assertRaises(TtsError):
                synthesize_voice_stage(
                    script,
                    project_dir=proj,
                    provider=provider,
                    voice_id="v_ckpt",
                    pre_equalize_fn=_fake_pre_equalize,
                )
            self.assertEqual(calls["n"], 3)
            self.assertFalse((proj / "04_voice_manifest.json").exists())
            self.assertTrue((proj / "audio/.voice_checkpoint.json").is_file())
            self.assertTrue((proj / "audio/ch01.wav").is_file())
            self.assertTrue((proj / "audio/ch02.wav").is_file())

            # Second run recovers: ch01 and ch02 MUST hit checkpoint cache (0 extra TTS calls)
            calls["fail_third"] = False
            manifest = synthesize_voice_stage(
                script,
                project_dir=proj,
                provider=provider,
                voice_id="v_ckpt",
                pre_equalize_fn=_fake_pre_equalize,
            )
            self.assertEqual(calls["n"], 4)  # Only ch03 retried once; ch01 & ch02 were NOT re-billed
            self.assertTrue(manifest.chapters[0].cache_hit)
            self.assertEqual(manifest.chapters[0].cost_usd, 0.0)
            self.assertTrue(manifest.chapters[1].cache_hit)
            self.assertEqual(manifest.chapters[1].cost_usd, 0.0)
            self.assertFalse(manifest.chapters[2].cache_hit)
            self.assertTrue((proj / "04_voice_manifest.json").is_file())
            self.assertFalse((proj / "audio/.voice_checkpoint.json").exists())

    def test_checkpoint_preserves_downstream_chapters_when_ch01_edited_and_interrupted(self) -> None:
        md_v1 = (
            "# 改首章中断防重复计费测试\n\n"
            "## Chapter [ch01] 第一章\n### Beat [b01]\n第一章原始正文内容足够长，用来验证修改首章后不抹除后续章节断点。\n\n"
            "## Chapter [ch02] 第二章\n### Beat [b01]\n第二章正文内容保持不变，应该在多次中断后持续命中断点缓存。\n\n"
            "## Chapter [ch03] 第三章\n### Beat [b01]\n第三章正文内容用来触发前两次运行的网络故障与第三次恢复。\n"
        )
        md_v2 = md_v1.replace("第一章原始正文内容", "第一章修改后的全新正文")
        s1 = ScriptCompiledArtifact.model_validate(compile_script_markdown(md_v1, job_id="job_ckpt_edit")[0].artifact)
        s2 = ScriptCompiledArtifact.model_validate(compile_script_markdown(md_v2, job_id="job_ckpt_edit")[0].artifact)
        wav = _make_sine_wav_bytes(duration_s=0.6)

        called_texts: List[str] = []
        fail_on_third_chapter = {"flag": True}

        def transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            payload = json.loads(body.decode("utf-8"))
            txt = payload["text"]
            called_texts.append(txt)
            if fail_on_third_chapter["flag"] and "第三章" in txt:
                return 503, b"temporary failure"
            return 200, wav

        provider = FishAudioAdapter(api_key="fish_test_key_123456", transport_fn=transport, max_retries=0)
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            # Run 1: ch01, ch02 succeed; ch03 fails -> checkpoint has ch01 & ch02
            with self.assertRaises(TtsError):
                synthesize_voice_stage(s1, project_dir=proj, provider=provider, voice_id="v1", pre_equalize_fn=_fake_pre_equalize)
            self.assertEqual(len(called_texts), 3)

            # Run 2: edit ch01 and interrupt again on ch03 -> ch01 re-synthesizes, ch02 hits cache,
            # and checkpoint MUST still retain ch02 right after ch01 finishes!
            with self.assertRaises(TtsError):
                synthesize_voice_stage(s2, project_dir=proj, provider=provider, voice_id="v1", pre_equalize_fn=_fake_pre_equalize)
            cp_raw = json.loads((proj / "audio/.voice_checkpoint.json").read_text(encoding="utf-8"))
            self.assertIn("ch01", cp_raw["chapters"])
            self.assertIn("ch02", cp_raw["chapters"])
            # Run 2 only called ch01 + ch03 (NOT ch02!)
            self.assertEqual(len(called_texts), 5)
            self.assertEqual(sum(1 for t in called_texts if "第二章" in t), 1)

            # Run 3: recover -> only ch03 synthesized; ch01 & ch02 both cache hits
            fail_on_third_chapter["flag"] = False
            manifest = synthesize_voice_stage(s2, project_dir=proj, provider=provider, voice_id="v1", pre_equalize_fn=_fake_pre_equalize)
            self.assertEqual(sum(1 for t in called_texts if "第二章" in t), 1)
            self.assertTrue(manifest.chapters[0].cache_hit)
            self.assertTrue(manifest.chapters[1].cache_hit)
            self.assertFalse(manifest.chapters[2].cache_hit)

    def test_fish_empty_voice_preflight_and_true_peak_gate(self) -> None:
        script = _compile_sample_script()
        wav = _make_sine_wav_bytes(duration_s=0.6)
        calls = {"n": 0}

        def transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> Tuple[int, bytes]:
            calls["n"] += 1
            return 200, wav

        provider = FishAudioAdapter(api_key="fish_test_key_123456", transport_fn=transport)
        with tempfile.TemporaryDirectory() as td:
            # Empty voice_id + no ref_audio must fail BEFORE creating project_dir or audio/
            nonexistent_proj = Path(td) / "should_not_exist"
            with self.assertRaises(TtsError) as ctx:
                synthesize_voice_stage(
                    script,
                    project_dir=nonexistent_proj,
                    provider=provider,
                    voice_id="   ",
                    pre_equalize_fn=_fake_pre_equalize,
                )
            self.assertEqual(ctx.exception.code, "TTS_VOICE_ID_REQUIRED")
            self.assertFalse(nonexistent_proj.exists())
            self.assertEqual(calls["n"], 0)

            # True peak > -2.5 dBTP cached in dev mode must be invalidated under prod=True
            proj_tp = Path(td) / "tp_gate"
            def hot_tp_eq(
                raw_audio_bytes: bytes,
                output_wav_path: Path,
                *,
                prod: bool = False,
                **_: Any,
            ) -> AudioQCResult:
                if prod:
                    raise VoiceStageError("AUDIO_QC_TRUE_PEAK_EXCEEDED", "tp > -2.5 in prod")
                output_wav_path.parent.mkdir(parents=True, exist_ok=True)
                output_wav_path.write_bytes(raw_audio_bytes)
                return AudioQCResult(
                    duration_ms=1500,
                    sample_rate_hz=48000,
                    channels=1,
                    peak_dbfs=-2.0,
                    input_i_lufs=-20.0,
                    input_tp_dbtp=-3.0,
                    measured_i_lufs=-18.0,
                    measured_tp_dbtp=-2.0,
                    loudnorm_mode="linear",
                    warnings=["AUDIO_QC_TRUE_PEAK_DRIFT_WARN"],
                )

            m_dev = synthesize_voice_stage(script, project_dir=proj_tp, provider=provider, voice_id="v1", prod=False, pre_equalize_fn=hot_tp_eq)
            self.assertEqual(m_dev.chapters[0].qc.measured_tp_dbtp, -2.0)
            self.assertEqual(calls["n"], 1)
            with self.assertRaises(VoiceStageError) as ctx_tp:
                synthesize_voice_stage(script, project_dir=proj_tp, provider=provider, voice_id="v1", prod=True, pre_equalize_fn=hot_tp_eq)
            self.assertEqual(ctx_tp.exception.code, "AUDIO_QC_TRUE_PEAK_EXCEEDED")
            self.assertEqual(calls["n"], 2)


class TestM0AndM1AssetAndLayoutBackfill(unittest.TestCase):
    def test_visual_registry_search(self) -> None:
        reg = load_visual_registry()
        self.assertGreaterEqual(len(reg["primitives"]), 10)
        hits = search_visual_registry("对比 柱状图 趋势", top_k=5)
        self.assertGreater(len(hits), 0)
        primitives = {h["primitive"] for h in hits}
        self.assertTrue("data_chart" in primitives or "comparison_split" in primitives)

    def test_asset_pack_import_and_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            packs_root = td_path / "packs"
            good_zip = td_path / "my_pack.zip"
            img_bytes = b"\x89PNG\r\n\x1a\nfake_png_payload"
            pack_meta = {
                "pack_id": "tech_clean_v1",
                "version": "1.0.0",
                "license": "mit",
                "files": {
                    "icons/chip.png": sha256_bytes(img_bytes),
                },
            }
            with zipfile.ZipFile(good_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("pack.json", json.dumps(pack_meta))
                zf.writestr("icons/chip.png", img_bytes)

            rec = import_asset_pack_zip(good_zip, packs_root=packs_root)
            self.assertEqual(rec.pack_id, "tech_clean_v1")
            self.assertTrue((Path(rec.install_dir) / "icons/chip.png").is_file())

            # Zip-slip traversal MUST be rejected
            slip_zip = td_path / "slip.zip"
            with zipfile.ZipFile(slip_zip, "w") as zf:
                zf.writestr("pack.json", json.dumps(pack_meta))
                zf.writestr("../escape.txt", b"pwned")
            with self.assertRaises(AssetPackError) as ctx:
                import_asset_pack_zip(slip_zip, packs_root=packs_root)
            self.assertIn("PACK_PATH_ESCAPE", str(ctx.exception))

            # Tampered SHA-256 in pack.json MUST be rejected
            bad_hash_zip = td_path / "bad_hash.zip"
            with zipfile.ZipFile(bad_hash_zip, "w") as zf:
                zf.writestr("pack.json", json.dumps(pack_meta))
                zf.writestr("icons/chip.png", b"tampered_bytes")
            with self.assertRaises(AssetPackError) as ctx2:
                import_asset_pack_zip(bad_hash_zip, packs_root=packs_root)
            self.assertIn("SHA256_MISMATCH", str(ctx2.exception))

            # Case-insensitive duplicate entry MUST be rejected on all platforms (prevents macOS APFS overwrite)
            case_dup_zip = td_path / "case_dup.zip"
            style_bytes = b"theme: dark\n"
            case_meta = {
                "pack_id": "case_dup_v1",
                "version": "1.0.0",
                "files": {
                    "Style.yaml": sha256_bytes(style_bytes),
                    "style.yaml": sha256_bytes(style_bytes),
                },
            }
            with zipfile.ZipFile(case_dup_zip, "w") as zf:
                zf.writestr("pack.json", json.dumps(case_meta))
                zf.writestr("Style.yaml", style_bytes)
                zf.writestr("style.yaml", style_bytes)
            with self.assertRaises(AssetPackError) as ctx3:
                import_asset_pack_zip(case_dup_zip, packs_root=packs_root)
            self.assertIn("PACK_DUPLICATE_ENTRY", str(ctx3.exception))

            # overwrite=True MUST roll back existing pack if shutil.move fails mid-install
            from unittest import mock
            orig_chip = Path(rec.install_dir) / "icons/chip.png"
            self.assertEqual(orig_chip.read_bytes(), img_bytes)
            with mock.patch("backend.core.asset_pack.shutil.move", side_effect=OSError("simulated disk full")):
                with self.assertRaises(OSError):
                    import_asset_pack_zip(good_zip, packs_root=packs_root, overwrite=True)
            self.assertTrue(orig_chip.is_file())
            self.assertEqual(orig_chip.read_bytes(), img_bytes)
            # No leftover .old backup directory
            self.assertEqual([p.name for p in packs_root.iterdir() if ".old." in p.name], [])

    def test_storyboard_diversity_gate_and_protected_beat(self) -> None:
        md = (
            "# 多样性与保护测试\n\n"
            "## Chapter [ch01] 第一章\n"
            "### Beat [b01]\n第一句核心观点说明系统架构的基本原则。\n\n"
            "### Beat [b02]\n第二句继续补充核心观点与关键设计动机。\n\n"
            "### Beat [b03]\n第三句解释为什么我们需要保持视觉节奏变化。\n\n"
            "### Beat [b04]\n第四句总结这一章节最重要的结论内容。\n"
        )
        script = compile_script_markdown(md, job_id="job_div_test")[0].artifact

        # 4 consecutive identical concept_card beats -> triggers both dominance (>50%) and 3-in-a-row warnings
        monotone_yaml = """
schema_version: "1.0"
theme_id: "default"
chapters:
  - chapter_id: "ch01"
    beats:
      - beat_id: "b01"
        variant: "hero"
        payload:
          primitive: "editorial_card"
          title: "架构原则一"
          bullets: ["简洁清晰", "模块解耦"]
      - beat_id: "b02"
        variant: "hero"
        payload:
          primitive: "editorial_card"
          title: "架构原则二"
          bullets: ["高内聚", "低耦合"]
      - beat_id: "b03"
        variant: "hero"
        payload:
          primitive: "editorial_card"
          title: "架构原则三"
          bullets: ["视觉多样", "节奏明快"]
      - beat_id: "b04"
        variant: "hero"
        payload:
          primitive: "editorial_card"
          title: "架构原则四"
          bullets: ["总结回顾", "落地验证"]
"""
        sb_res, _ = compile_storyboard_yaml(monotone_yaml, script_compiled=script, job_id="job_div_test")
        compiled, warnings = sb_res.artifact, sb_res.warnings
        self.assertEqual(len(compiled["chapters"][0]["beats"]), 4)
        self.assertTrue(any("LAYOUT_MONOTONY_DOMINANCE" in w for w in warnings))
        self.assertTrue(any("LAYOUT_MONOTONY_" in w for w in warnings))

        # strict_diversity=True MUST fail-fast
        with self.assertRaises(StoryboardCompileError) as ctx:
            compile_storyboard_yaml(monotone_yaml, script_compiled=script, job_id="job_div_test", strict_diversity=True)
        self.assertIn("LAYOUT_MONOTONY", str(ctx.exception))

        # protected: true beat with broken payload MUST NOT trigger Auto-Repair
        protected_broken_yaml = """
schema_version: "1.0"
theme_id: "default"
chapters:
  - chapter_id: "ch01"
    beats:
      - beat_id: "b01"
        protected: true
        payload:
          primitive: "editorial_card"
          title: "缺少bullets的受保护镜头"
      - beat_id: "b02"
        payload:
          primitive: "editorial_card"
          title: "正常镜头二"
          bullets: ["条目一"]
      - beat_id: "b03"
        payload:
          primitive: "editorial_card"
          title: "正常镜头三"
          bullets: ["条目二"]
      - beat_id: "b04"
        payload:
          primitive: "editorial_card"
          title: "正常镜头四"
          bullets: ["条目三"]
"""
        repair_calls = {"n": 0}

        class _CountingLLM:
            def complete_json(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
                repair_calls["n"] += 1
                return {"headline": "修复后", "bullets": ["a"]}

        with self.assertRaises(StoryboardCompileError) as ctx2:
            compile_storyboard_yaml(
                protected_broken_yaml,
                script_compiled=script,
                job_id="job_div_test",
                auto_repair=True,
                llm_client=_CountingLLM(),  # type: ignore[arg-type]
            )
        self.assertIn("PROTECTED_BEAT_MODIFICATION_BLOCKED", str(ctx2.exception))
        self.assertEqual(repair_calls["n"], 0)

    def test_cli_registers_assets_and_voice(self) -> None:
        parser = build_parser()
        args_search = parser.parse_args(["assets", "search", "对比"])
        self.assertEqual(args_search.command, "assets")
        rc = cli_main(["assets", "search", "柱状图", "--json"])
        self.assertEqual(rc, 0)

        args_voice = parser.parse_args(
            ["voice", "02_script_compiled.json", "--provider", "edge_tts"]
        )
        self.assertEqual(args_voice.command, "voice")
        self.assertEqual(args_voice.provider, "edge_tts")


if __name__ == "__main__":
    unittest.main()
