"""M2-1 unit & contract tests: Local Import Manifest + explicit asr_backend + doctor + CLI."""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from backend.cli.main import main as cli_main
from backend.core.hardware import format_doctor_report, run_hardware_probe
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.providers.asr.base import AsrError
from backend.providers.asr.transcribe import (
    DevStubAsrProvider,
    OpenAICompatAsrProvider,
    Qwen3AsrLocalProvider,
    create_asr_transcriber,
)
from backend.ref.manifest import (
    DEFAULT_USER_RIGHTS_NOTICE,
    LocalImportManifest,
    RefManifestError,
    load_import_manifest,
    mark_item_status,
    scan_and_update_manifest,
)


def _write_test_wav(path: Path, duration_s: float = 2.0, sr: int = 16000) -> None:
    n = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<h", 0) * n)


class TestM21ImportManifestAndAsr(unittest.TestCase):
    def test_01_incremental_scan_and_checkpoint_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "refs"
            (root / "talks").mkdir(parents=True)
            (root / "talks" / "ep01.md").write_text("# 第一期\n这是科普文案。", encoding="utf-8")
            _write_test_wav(root / "audio_01.wav", duration_s=3.0)
            (root / "notes.tmp").write_text("ignored extension", encoding="utf-8")
            (root / ".hidden.md").write_text("ignored dotfile", encoding="utf-8")

            r1 = scan_and_update_manifest(root)
            self.assertEqual(len(r1.manifest.items), 2)
            self.assertEqual(len(r1.added_ids), 2)
            self.assertEqual(r1.manifest.user_rights_notice, DEFAULT_USER_RIGHTS_NOTICE)
            kinds = {it.rel_path: it.kind for it in r1.manifest.items}
            self.assertEqual(kinds, {"audio_01.wav": "audio", "talks/ep01.md": "transcript"})

            # Mark ep01 as analyzed and audio_01 as transcribed
            by_rel = {it.rel_path: it for it in r1.manifest.items}
            mark_item_status(
                r1.manifest_path,
                by_rel["talks/ep01.md"].item_id,
                status="analyzed",
                analysis_path="out/ep01_analysis.json",
            )
            mark_item_status(
                r1.manifest_path,
                by_rel["audio_01.wav"].item_id,
                status="transcribed",
                transcript_path="out/audio_01.json",
                duration_ms=3000,
            )

            # Re-scan unchanged -> checkpoints preserved
            r2 = scan_and_update_manifest(root)
            self.assertEqual(len(r2.unchanged_ids), 2)
            self.assertEqual(len(r2.added_ids), 0)
            self.assertEqual(len(r2.updated_ids), 0)
            by_rel2 = {it.rel_path: it for it in r2.manifest.items}
            self.assertEqual(by_rel2["talks/ep01.md"].status, "analyzed")
            self.assertEqual(by_rel2["talks/ep01.md"].analysis_path, "out/ep01_analysis.json")
            self.assertEqual(by_rel2["audio_01.wav"].status, "transcribed")

            # Modify ep01.md -> SHA-256 changed -> checkpoint invalidated to pending
            (root / "talks" / "ep01.md").write_text("# 第一期\n更新后的科普文案。", encoding="utf-8")
            r3 = scan_and_update_manifest(root)
            self.assertEqual(r3.updated_ids, [by_rel["talks/ep01.md"].item_id])
            by_rel3 = {it.rel_path: it for it in r3.manifest.items}
            self.assertEqual(by_rel3["talks/ep01.md"].status, "pending")
            self.assertIsNone(by_rel3["talks/ep01.md"].analysis_path)
            self.assertEqual(by_rel3["audio_01.wav"].status, "transcribed")

            # Delete audio_01.wav -> kept with warning by default, removed with prune_missing=True
            (root / "audio_01.wav").unlink()
            r4 = scan_and_update_manifest(root, prune_missing=False)
            self.assertEqual(r4.missing_rel_paths, ["audio_01.wav"])
            self.assertEqual(len(r4.manifest.items), 2)
            self.assertTrue(any("REF_ITEM_MISSING_ON_DISK" in w for w in r4.warnings))

            r5 = scan_and_update_manifest(root, prune_missing=True)
            self.assertEqual(len(r5.pruned_ids), 1)
            self.assertEqual(len(r5.manifest.items), 1)

    def test_02_manifest_security_symlinks_and_path_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "refs"
            root.mkdir()
            ext = Path(td) / "secret.md"
            ext.write_text("secret", encoding="utf-8")
            (root / "escape.md").symlink_to(ext)

            with self.assertRaises(RefManifestError) as ctx:
                scan_and_update_manifest(root)
            self.assertEqual(ctx.exception.code, "REF_SYMLINK_FORBIDDEN")

            (root / "escape.md").unlink()
            (root / "ok.md").write_text("ok", encoding="utf-8")
            res = scan_and_update_manifest(root)
            item_id = res.manifest.items[0].item_id

            # Path traversal in mark_item_status MUST be rejected
            with self.assertRaises(RefManifestError) as ctx2:
                mark_item_status(res.manifest_path, item_id, status="analyzed", analysis_path="../escape.json")
            self.assertEqual(ctx2.exception.code, "REF_ITEM_UPDATE_INVALID")

            # Corrupt manifest JSON MUST raise REF_MANIFEST_INVALID
            res.manifest_path.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(RefManifestError) as ctx3:
                load_import_manifest(res.manifest_path)
            self.assertEqual(ctx3.exception.code, "REF_MANIFEST_INVALID")

    def test_03_openai_compat_asr_multipart_costguard_retry_and_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "sample.wav"
            _write_test_wav(wav_p, duration_s=60.0)

            captured_urls = []
            captured_auth = []
            calls = {"n": 0}

            def _transport(req, timeout_s):
                calls["n"] += 1
                captured_urls.append(req.full_url)
                captured_auth.append(req.get_header("Authorization"))
                if calls["n"] == 1:
                    return 429, {"Retry-After": "0"}, b'{"error":"rate_limited"}'
                payload = {
                    "text": "天空为什么是蓝色的？",
                    "language": "zh",
                    "duration": 60.0,
                    "segments": [
                        {"start": 0.0, "end": 30.0, "text": "天空为什么"},
                        {"start": 30.0, "end": 60.0, "text": "是蓝色的？"},
                    ],
                }
                return 200, {}, json.dumps(payload, ensure_ascii=False).encode("utf-8")

            guard = CostGuard(max_cost_usd=0.05)
            tel = TelemetryRecorder(job_id="m2_1_test", cost_guard=guard)
            provider = OpenAICompatAsrProvider(
                api_key="sk-test-secret-99999",
                base_url="https://api.example.com/v1",
                model="whisper-1",
                usd_per_min=0.006,
                transport=_transport,
                sleep_fn=lambda _: None,
            )
            res = provider.transcribe(wav_p, language="zh", cost_guard=guard, telemetry=tel)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(captured_urls[0], "https://api.example.com/v1/audio/transcriptions")
            self.assertEqual(captured_auth[0], "Bearer sk-test-secret-99999")
            self.assertEqual(len(res.segments), 2)
            self.assertEqual(res.duration_ms, 60000)
            self.assertAlmostEqual(res.cost_usd, 0.006, places=6)
            self.assertAlmostEqual(guard.spent_usd, 0.006, places=6)

            # Budget circuit breaker MUST trip before call
            tight_guard = CostGuard(max_cost_usd=0.001)
            with self.assertRaises(CostBudgetExceededError):
                provider.transcribe(wav_p, language="zh", cost_guard=tight_guard)

            # Secret scrubbing on HTTP 500
            def _err_transport(req, timeout_s):
                return 500, {}, b"Upstream error for sk-test-secret-99999"

            err_provider = OpenAICompatAsrProvider(
                api_key="sk-test-secret-99999",
                base_url="https://api.example.com/v1",
                max_retries=0,
                transport=_err_transport,
            )
            with self.assertRaises(AsrError) as err_ctx:
                err_provider.transcribe(wav_p)
            self.assertNotIn("sk-test-secret-99999", str(err_ctx.exception))
            self.assertIn("[REDACTED]", str(err_ctx.exception))

    def test_04_asr_ssrf_and_qwen3_and_dev_stub_guards(self) -> None:
        # SSRF blocked
        with self.assertRaises(AsrError) as ctx:
            OpenAICompatAsrProvider(api_key="sk-abc", base_url="http://169.254.169.254/v1")
        self.assertIn(ctx.exception.code, ("ASR_INSECURE_HTTP", "ASR_SSRF_BLOCKED"))

        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "clip.wav"
            _write_test_wav(wav_p, duration_s=2.0)

            # Qwen3AsrLocalProvider with injectable runner works cleanly with $0.00 cost
            qwen = Qwen3AsrLocalProvider(
                runner=lambda p, m, l: {"text": "本地转写测试", "duration": 2.0, "segments": [{"start": 0.0, "end": 2.0, "text": "本地转写测试"}]}
            )
            res = qwen.transcribe(wav_p)
            self.assertEqual(res.provider, "qwen3_asr")
            self.assertEqual(res.cost_usd, 0.0)
            self.assertEqual(res.text, "本地转写测试")

            # Without qwen_asr installed -> clear error
            with mock.patch("backend.providers.asr.transcribe.is_qwen3_asr_installed", return_value=False):
                qwen_real = Qwen3AsrLocalProvider()
                with self.assertRaises(AsrError) as q_err:
                    qwen_real.transcribe(wav_p)
                self.assertEqual(q_err.exception.code, "ASR_QWEN3_NOT_INSTALLED")

            # DevStubAsrProvider forbidden in --prod
            stub = create_asr_transcriber("dev_stub")
            self.assertIsInstance(stub, DevStubAsrProvider)
            with self.assertRaises(AsrError) as p_err:
                stub.transcribe(wav_p, prod=True)
            self.assertEqual(p_err.exception.code, "DEV_ASR_FORBIDDEN_IN_PROD")

    def test_05_doctor_probe_and_cli_ref_subcommands(self) -> None:
        with mock.patch.dict(os.environ, {"KNOWFLOW_ASR_API_KEY": "sk-dummy", "KNOWFLOW_ASR_BACKEND": "openai_compat"}):
            rep = run_hardware_probe(run_smoke_encode=False)
            self.assertEqual(rep.asr_backend["selected_backend"], "openai_compat")
            self.assertTrue(rep.asr_backend["openai_compat_configured"])
            self.assertTrue(rep.asr_backend["ready"])
            txt = format_doctor_report(rep)
            self.assertIn("qwen3_asr=", txt)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "local_refs"
            src.mkdir()
            (src / "script_01.md").write_text("# 标题\n正文内容", encoding="utf-8")

            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(["ref", "import-manifest", str(src), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            self.assertEqual(out["total_items"], 1)
            self.assertEqual(out["added_count"], 1)

            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc2 = cli_main(["ref", "status", out["manifest_path"], "--json"])
            self.assertEqual(rc2, 0)
            st = json.loads(buf2.getvalue())
            self.assertTrue(st["ok"])
            self.assertEqual(st["status_counts"]["pending"], 1)

            # Missing dir -> structured JSON error
            buf3 = io.StringIO()
            with mock.patch("sys.stdout", buf3):
                rc3 = cli_main(["ref", "import-manifest", str(Path(td) / "nonexistent"), "--json"])
            self.assertEqual(rc3, 1)
            err = json.loads(buf3.getvalue())
            self.assertFalse(err["ok"])
            self.assertEqual(err["error_code"], "REF_SOURCE_DIR_MISSING")



    def test_06_adversarial_hardening_regression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "refs"
            src.mkdir()
            (src / "ep.md").write_text("测试文案", encoding="utf-8")
            wav_p = Path(td) / "clip.wav"
            _write_test_wav(wav_p, duration_s=1.0)

            # 1. CLI --json invalid --language / --manifest-id emit structured JSON (never uncaught ValidationError)
            for extra in (["--language", ""], ["--manifest-id", ""], ["--manifest-id", "x" * 129]):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli_main(["ref", "import-manifest", str(src), *extra, "--json"])
                self.assertEqual(rc, 1)
                err = json.loads(buf.getvalue())
                self.assertFalse(err["ok"])
                self.assertEqual(err["error_code"], "REF_INVALID_ARGUMENT")

            # 2. base_url with query string or fragment MUST be rejected
            for bad_url in ("https://api.openai.com/v1?token=secret", "https://api.openai.com/v1#frag"):
                with self.assertRaises(AsrError) as ctx:
                    OpenAICompatAsrProvider(api_key="sk-test", base_url=bad_url)
                self.assertEqual(ctx.exception.code, "ASR_INVALID_ENDPOINT")

            # 3. Qwen3AsrLocalProvider validates max_upload_mb & catches runner serialization errors
            for bad_mb in (float("nan"), float("inf"), -1.0, 0.0, True):
                with self.assertRaises(ValueError):
                    Qwen3AsrLocalProvider(max_upload_mb=bad_mb)  # type: ignore[arg-type]

            bad_runner = Qwen3AsrLocalProvider(runner=lambda p, m, l: {"bad": object()})
            with self.assertRaises(AsrError) as r_err:
                bad_runner.transcribe(wav_p)
            self.assertEqual(r_err.exception.code, "ASR_QWEN3_RUNTIME_ERROR")

            # 4. Boolean segment timestamps skipped; out-of-order segments compute max end_ms
            def _out_of_order_transport(req, timeout_s):
                payload = {
                    "text": "a b",
                    "duration": 1.0,
                    "segments": [
                        {"start": True, "end": 2.0, "text": "bool_skip"},
                        {"start": 5.0, "end": 10.0, "text": "late"},
                        {"start": 0.0, "end": 2.0, "text": "early"},
                    ],
                }
                return 200, {}, json.dumps(payload).encode("utf-8")

            prov = OpenAICompatAsrProvider(api_key="sk-test", base_url="https://api.example.com/v1", transport=_out_of_order_transport)
            res = prov.transcribe(wav_p)
            self.assertEqual(len(res.segments), 2)
            self.assertEqual(res.duration_ms, 10000)


    def test_07_round2_strict_validation_regression(self) -> None:
        from backend.providers.asr.transcribe import TranscriptSegment

        # 1. OpenAICompatAsrProvider rejects invalid timeout_s & max_retries
        for bad_t in (0, -1, float("nan"), float("inf"), float("-inf"), True, False):
            with self.assertRaises(ValueError):
                OpenAICompatAsrProvider(api_key="sk-test", timeout_s=bad_t)  # type: ignore[arg-type]
        for bad_r in (-1, True, False):
            with self.assertRaises(ValueError):
                OpenAICompatAsrProvider(api_key="sk-test", max_retries=bad_r)  # type: ignore[arg-type]

        # 2. TranscriptSegment rejects bool timestamps
        with self.assertRaises(ValueError):
            TranscriptSegment(start_ms=False, end_ms=True, text="hi")  # type: ignore[arg-type]

        # 3. create_asr_transcriber('   ') falls back to default openai_compat
        prov_ws = create_asr_transcriber("   ", api_key="sk-test")
        self.assertIsInstance(prov_ws, OpenAICompatAsrProvider)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "refs"
            src.mkdir()
            (src / "ep.md").write_text("内容", encoding="utf-8")

            # 4. manifest_id and language reject control chars / traversal / spaces
            for bad_mid in ("my\nid", "my\x00id", "my id", "../escape", "bad/slash"):
                with self.assertRaises(RefManifestError) as m_err:
                    scan_and_update_manifest(src, manifest_id=bad_mid)
                self.assertEqual(m_err.exception.code, "REF_INVALID_ARGUMENT")

            for bad_lang in ("zh\nen", "zh\x00", "zh en", "123"):
                with self.assertRaises(RefManifestError) as l_err:
                    scan_and_update_manifest(src, language=bad_lang)
                self.assertEqual(l_err.exception.code, "REF_INVALID_ARGUMENT")

            # 5. Non-string text fields in ASR payload are ignored (not str()-coerced)
            wav_p = Path(td) / "clip.wav"
            _write_test_wav(wav_p, duration_s=1.0)
            prov = OpenAICompatAsrProvider(
                api_key="sk-test",
                base_url="https://api.example.com/v1",
                transport=lambda req, t: (
                    200,
                    {},
                    json.dumps(
                        {
                            "text": 123,
                            "duration": 1.0,
                            "segments": [{"start": 0.0, "end": 1.0, "text": ["bad"]}],
                        }
                    ).encode("utf-8"),
                ),
            )
            res = prov.transcribe(wav_p)
            self.assertEqual(res.text, "")
            self.assertEqual(res.segments, [])


    def test_08_round3_fuzz_hardening_regression(self) -> None:
        from backend.providers.asr.transcribe import _parse_openai_transcription_payload

        # 1. Huge float / int timestamps never raise OverflowError
        for raw_bytes in (
            b'{"duration": 1e308, "text": "hi"}',
            b'{"duration": ' + b"9" * 400 + b', "text": "hi"}',
            b'{"segments": [{"start": 1e308, "end": 1e308, "text": "hi"}]}',
            b'{"segments": [{"start": ' + b"9" * 400 + b', "end": 1, "text": "hi"}]}',
            b'{"segments": [{"start": -1e308, "end": -1e307, "text": "hi"}]}',
        ):
            res = _parse_openai_transcription_payload(
                raw_bytes,
                fallback_dur_ms=2000,
                fallback_lang="zh",
                provider="openai_compat",
                model="whisper-1",
                cost_usd=0.0,
            )
            self.assertEqual(res.duration_ms, 2000)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "refs"
            src.mkdir()
            (src / "ep.md").write_text("测试", encoding="utf-8")

            # 2. Trailing newline bypass blocked by \Z
            with self.assertRaises(RefManifestError) as nl_err:
                scan_and_update_manifest(src, manifest_id="abc\n")
            self.assertEqual(nl_err.exception.code, "REF_INVALID_ARGUMENT")

            # 3. manifest_path parent is regular file -> structured CLI JSON error (not uncaught FileExistsError)
            blocker = Path(td) / "blocker_file"
            blocker.write_text("not a dir", encoding="utf-8")
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(["ref", "import-manifest", str(src), "--manifest", str(blocker / "m.json"), "--json"])
            self.assertEqual(rc, 1)
            err = json.loads(buf.getvalue())
            self.assertFalse(err["ok"])
            self.assertEqual(err["error_code"], "REF_MANIFEST_IO_ERROR")

            # 4. mark_item_status rejects bool / str duration_ms
            scan_res = scan_and_update_manifest(src)
            item_id = scan_res.manifest.items[0].item_id
            for bad_dur in (True, False, "100"):
                with self.assertRaises(RefManifestError) as d_err:
                    mark_item_status(scan_res.manifest_path, item_id, status="transcribed", duration_ms=bad_dur)  # type: ignore[arg-type]
                self.assertEqual(d_err.exception.code, "REF_ITEM_UPDATE_INVALID")


    def test_09_external_review_hardening_regression(self) -> None:
        import sys
        import types
        from backend.providers.asr.transcribe import _parse_openai_transcription_payload, estimate_audio_duration_ms

        with tempfile.TemporaryDirectory() as td:
            # 1. [P1] Compressed audio duration: ffprobe first, 32kbps (4000 B/s) conservative fallback -> pre-call budget trips
            fake_mp3 = Path(td) / "speech_32kbps_10min.mp3"
            fake_mp3.write_bytes(b"\x00" * (2_400_000))  # 2.4 MB (~10 min at 32 kbps)
            with mock.patch("backend.providers.asr.transcribe._probe_duration_ms_ffprobe", return_value=None):
                est_ms = estimate_audio_duration_ms(fake_mp3)
                self.assertEqual(est_ms, 2_400_000)  # 2400s = 40 min conservative 8 kbps floor
                guard = CostGuard(max_cost_usd=0.02)
                called = {"n": 0}
                prov = OpenAICompatAsrProvider(
                    api_key="sk-test",
                    base_url="https://api.example.com/v1",
                    usd_per_min=0.006,
                    transport=lambda req, t: (called.__setitem__("n", called["n"] + 1) or (200, {}, b"{}")),
                )
                with self.assertRaises(CostBudgetExceededError) as b_err:
                    prov.transcribe(fake_mp3, cost_guard=guard)
                self.assertEqual(b_err.exception.phase, "pre_call_estimate")
                self.assertEqual(called["n"], 0)  # API call NEVER fired

            # 2. [P1] All-blank segments still falls back to single full-span segment from top-level text
            raw_blank_segs = json.dumps(
                {
                    "text": "这是一段有效的科普转写文本",
                    "duration": 5.0,
                    "segments": [{"start": 0.0, "end": 1.0, "text": "   "}],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            parsed = _parse_openai_transcription_payload(
                raw_blank_segs,
                fallback_dur_ms=5000,
                fallback_lang="zh",
                provider="openai_compat",
                model="whisper-1",
                cost_usd=0.0,
            )
            self.assertEqual(len(parsed.segments), 1)
            self.assertEqual(parsed.segments[0].text, "这是一段有效的科普转写文本")
            self.assertEqual(parsed.segments[0].end_ms, 5000)

            # 3. [P2] Content change clears duration_ms; mark_item_status(analysis_path=None) explicitly clears pointer
            src = Path(td) / "refs"
            src.mkdir()
            clip = src / "clip.wav"
            _write_test_wav(clip, duration_s=3.0)
            r1 = scan_and_update_manifest(src)
            iid = r1.manifest.items[0].item_id
            mark_item_status(
                r1.manifest_path,
                iid,
                status="analyzed",
                transcript_path="out/clip.json",
                analysis_path="out/a.json",
                duration_ms=3000,
            )
            # Explicit None clears analysis_path while omitted transcript_path stays intact
            m_cleared = mark_item_status(r1.manifest_path, iid, status="pending", analysis_path=None)
            self.assertIsNone(m_cleared.items[0].analysis_path)
            self.assertEqual(m_cleared.items[0].transcript_path, "out/clip.json")
            self.assertEqual(m_cleared.items[0].duration_ms, 3000)
            # Replace clip.wav content -> duration_ms MUST reset to None
            _write_test_wav(clip, duration_s=5.0)
            r2 = scan_and_update_manifest(src)
            self.assertEqual(r2.manifest.items[0].status, "pending")
            self.assertIsNone(r2.manifest.items[0].duration_ms)
            self.assertIsNone(r2.manifest.items[0].transcript_path)

            # 4. [P2] Qwen3AsrLocalProvider caches loaded model across repeated transcribe() calls
            load_calls = {"n": 0}

            class _FakeModel:
                def transcribe(self, path_str, language="zh"):
                    return {"text": "缓存权重测试", "duration": 1.0, "segments": [{"start": 0.0, "end": 1.0, "text": "缓存权重测试"}]}

            fake_mod = types.ModuleType("qwen_asr")
            fake_mod.load_model = lambda m: (load_calls.__setitem__("n", load_calls["n"] + 1) or _FakeModel())  # type: ignore[attr-defined]
            with mock.patch("backend.providers.asr.transcribe.is_qwen3_asr_installed", return_value=True):
                with mock.patch.dict(sys.modules, {"qwen_asr": fake_mod}):
                    q_prov = Qwen3AsrLocalProvider(model="Qwen/Qwen3-ASR-1.7B")
                    for _ in range(3):
                        q_res = q_prov.transcribe(clip)
                        self.assertEqual(q_res.text, "缓存权重测试")
            self.assertEqual(load_calls["n"], 1)

            # 5. [Minor] doctor explicitly flags dev_stub / unknown KNOWFLOW_ASR_BACKEND
            with mock.patch.dict(os.environ, {"KNOWFLOW_ASR_BACKEND": "typo_backend"}):
                rep = run_hardware_probe(run_smoke_encode=False)
                self.assertFalse(rep.asr_backend["ready"])
                self.assertIn("ASR_UNKNOWN_BACKEND", rep.asr_backend["warning"] or "")
                txt = format_doctor_report(rep)
                self.assertIn("ready=NO", txt)
                self.assertIn("ASR_UNKNOWN_BACKEND", txt)


    def test_10_post_review_subagent_audit_regression(self) -> None:
        import sys
        import types
        from unittest.mock import patch
        from backend.core.hardware import _probe_asr_backend, format_doctor_report, run_hardware_probe
        from backend.core.security import Scrubber
        from backend.providers.asr.transcribe import (
            Qwen3AsrLocalProvider,
            _build_multipart_body,
            estimate_audio_duration_ms,
        )
        from backend.ref.manifest import RefManifestError, scan_and_update_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Corrupt/misnamed .wav falls through to ffprobe instead of skipping it
            fake_wav = root / "misnamed.wav"
            fake_wav.write_bytes(b"ID3" + b"\x00" * 20_000)
            with patch("backend.providers.asr.transcribe._probe_duration_ms_ffprobe", return_value=10_000):
                self.assertEqual(estimate_audio_duration_ms(fake_wav), 10_000)

            # 2. Multipart body sanitizes CRLF in fields and backslash/semicolon in filename
            _, body = _build_multipart_body(
                {"language": "zh\r\n--evil\r\nx"},
                file_field="file",
                filename='a\\b;c"d\r\ne.wav',
                file_bytes=b"abc",
                content_type="audio/wav",
            )
            body_text = body.decode("utf-8", errors="replace")
            self.assertNotIn("zh\r\n--evil", body_text)
            self.assertIn('filename="a_b_c_d__e.wav"', body_text)

            # 3. Qwen3AsrLocalProvider reloads model if self.model changes
            wav = root / "clip.wav"
            _write_test_wav(wav, duration_s=1.0)
            load_calls = []

            class _FakeModel:
                def __init__(self, name: str) -> None:
                    self._name = name

                def transcribe(self, path: str, language: str = "zh"):
                    return {"text": f"from:{self._name}", "duration": 1.0}

            fake_mod = types.SimpleNamespace(
                load_model=lambda m: (load_calls.append(m), _FakeModel(m))[1]
            )
            with (
                patch("backend.providers.asr.transcribe.is_qwen3_asr_installed", return_value=True),
                patch.dict(sys.modules, {"qwen_asr": fake_mod}),
            ):
                qp = Qwen3AsrLocalProvider(model="model-A")
                r1 = qp.transcribe(wav)
                qp.model = "model-B"
                r2 = qp.transcribe(wav)
                self.assertEqual(load_calls, ["model-A", "model-B"])
                self.assertEqual(r1.text, "from:model-A")
                self.assertEqual(r2.text, "from:model-B")

            # 4. Grandparent symlink ancestor rejected in scan_and_update_manifest
            src = root / "src"
            src.mkdir()
            (src / "a.txt").write_text("hello", encoding="utf-8")
            outside = root / "outside"
            outside.mkdir()
            gp_link = root / "gp_link"
            gp_link.symlink_to(outside)
            with self.assertRaises(RefManifestError) as cm:
                scan_and_update_manifest(src, manifest_path=gp_link / "sub" / "import_manifest.json")
            self.assertEqual(cm.exception.code, "REF_SYMLINK_FORBIDDEN")

            # 5. hardware.py scrubs secret/URL creds/newlines in KNOWFLOW_ASR_BACKEND,
            # normalizes whitespace-only to openai_compat, and sets overall_ready=False on unknown backend
            secret = "sk-proj-SUPERSECRET1234567890"
            with patch.dict(
                os.environ,
                {"OPENAI_API_KEY": secret, "KNOWFLOW_ASR_BACKEND": f"bad-{secret}\nFAKE: READY"},
                clear=False,
            ):
                info = _probe_asr_backend()
                self.assertNotIn(secret, info["selected_backend"])
                self.assertNotIn(secret.lower(), info["selected_backend"].lower())
                self.assertNotIn("\n", info["selected_backend"])
                self.assertNotIn(secret.lower(), (info["warning"] or "").lower())

            with patch.dict(os.environ, {"KNOWFLOW_ASR_BACKEND": "   "}, clear=False):
                info_ws = _probe_asr_backend()
                self.assertEqual(info_ws["selected_backend"], "openai_compat")
                self.assertIsNone(info_ws["warning"])

            with patch.dict(os.environ, {"KNOWFLOW_ASR_BACKEND": "unknown_bad_xyz"}, clear=False):
                rep = run_hardware_probe(cache_dir=root / "no_cache", run_smoke_encode=False, scrubber=None)
                self.assertFalse(rep.overall_ready)
                self.assertTrue(any("ASR_UNKNOWN_BACKEND" in i for i in rep.issues))
                txt = format_doctor_report(rep)
                self.assertNotIn("Status    : READY", txt)

            # 6. Round-2 audit regressions: KNOWFLOW_ASR_API_KEY scrubbing, whitespace-only key -> ready=False,
            # C1/bidi sanitization, and symlink/.. ancestor rejection
            custom_key = "kf_custom_asr_secret_9876543210"
            with patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "",
                    "KNOWFLOW_ASR_API_KEY": custom_key,
                    "KNOWFLOW_ASR_BACKEND": f"{custom_key}\x9b31m\u202eEVIL",
                    "KNOWFLOW_ASR_BASE_URL": f"https://example.com/v1?auth={custom_key}",
                },
                clear=False,
            ):
                info_custom = _probe_asr_backend()
                self.assertNotIn(custom_key, info_custom["selected_backend"])
                self.assertNotIn(custom_key, info_custom["openai_compat_base_url"])
                self.assertNotIn("\x9b", info_custom["selected_backend"])
                self.assertNotIn("\u202e", info_custom["selected_backend"])

            with patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "   \t  ", "KNOWFLOW_ASR_API_KEY": "  ", "KNOWFLOW_ASR_BACKEND": "openai_compat"},
                clear=False,
            ):
                info_blank_key = _probe_asr_backend()
                self.assertFalse(info_blank_key["openai_compat_configured"])
                self.assertFalse(info_blank_key["ready"])

            with self.assertRaises(RefManifestError) as cm_dotdot:
                scan_and_update_manifest(src, manifest_path=gp_link / ".." / "outside" / "import_manifest.json")
            self.assertEqual(cm_dotdot.exception.code, "REF_SYMLINK_FORBIDDEN")

            # 7. Round-3 audit regressions: trailing C1 char on valid backend name still rejected;
            # URL userinfo with unencoded '@' fully redacted
            with patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "sk-test123456789012345", "KNOWFLOW_ASR_BACKEND": "openai_compat\x9b"},
                clear=False,
            ):
                info_c1 = _probe_asr_backend()
                self.assertFalse(info_c1["ready"])
                self.assertIn("ASR_UNKNOWN_BACKEND", info_c1["warning"] or "")
            from backend.core.security import build_default_scrubber
            scrubbed_url = build_default_scrubber().scrub_text("https://user:p@ssw0rd@api.openai.com/v1")
            self.assertNotIn("ssw0rd", scrubbed_url)



    def test_11_external_conditional_go_fixes(self) -> None:
        import io
        import urllib.error
        import urllib.request
        from unittest.mock import patch
        from backend.providers.asr.base import AsrError
        from backend.providers.asr.transcribe import (
            MAX_ERROR_RESPONSE_BYTES,
            MAX_RESPONSE_BYTES,
            OpenAICompatAsrProvider,
            create_asr_transcriber,
        )

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            _write_test_wav(wav, duration_s=1.0)

            # 1. [P1] _default_transport blocks >32 MiB HTTP 200 response with ASR_RESPONSE_TOO_LARGE
            class _FakeResp:
                status = 200
                headers = {"Content-Type": "application/json"}

                def __init__(self, payload: bytes) -> None:
                    self._buf = io.BytesIO(payload)

                def read(self, n: int = -1) -> bytes:
                    return self._buf.read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            class _FakeOpener:
                def __init__(self, payload: bytes, *, raise_http_err: bool = False) -> None:
                    self._payload = payload
                    self._raise_http_err = raise_http_err

                def open(self, req, timeout=None):
                    if self._raise_http_err:
                        raise urllib.error.HTTPError(
                            req.full_url, 502, "Bad Gateway", {}, io.BytesIO(self._payload)
                        )
                    return _FakeResp(self._payload)

            prov = OpenAICompatAsrProvider(api_key="sk-test-1234567890", base_url="https://api.openai.com/v1")
            req = urllib.request.Request("https://api.openai.com/v1/audio/transcriptions", method="POST")

            oversized = b"x" * (MAX_RESPONSE_BYTES + 1024)
            with patch("urllib.request.build_opener", return_value=_FakeOpener(oversized)):
                with self.assertRaises(AsrError) as cm_big:
                    prov._default_transport(req, 10.0)
                self.assertEqual(cm_big.exception.code, "ASR_RESPONSE_TOO_LARGE")

            # Error branch caps read at MAX_ERROR_RESPONSE_BYTES (64 KiB)
            huge_err = b"E" * (MAX_ERROR_RESPONSE_BYTES * 3)
            with patch("urllib.request.build_opener", return_value=_FakeOpener(huge_err, raise_http_err=True)):
                code, _, err_body = prov._default_transport(req, 10.0)
                self.assertEqual(code, 502)
                self.assertEqual(len(err_body), MAX_ERROR_RESPONSE_BYTES)

            # 2. [P2] Reject CR/LF/NUL control chars in model and language
            with self.assertRaises(AsrError) as cm_m:
                OpenAICompatAsrProvider(api_key="sk-test-1234567890", model="whisper-1\r\nX-Injected: bad")
            self.assertEqual(cm_m.exception.code, "ASR_INVALID_ARGUMENT")

            with self.assertRaises(AsrError) as cm_l:
                prov.transcribe(wav, language="zh\r\nInjected")
            self.assertEqual(cm_l.exception.code, "ASR_INVALID_ARGUMENT")

            # 3. [P2] Retry-After: 0 sleeps 0.0s instead of falling back to 0.5s exponential backoff
            sleeps: list[float] = []
            calls = {"n": 0}

            def _transport_ra0(r, timeout_s):
                calls["n"] += 1
                if calls["n"] == 1:
                    return 429, {"retry-after": "0"}, b"rate limited"
                return 200, {}, b'{"text": "ok", "duration": 1.0}'

            prov_ra = OpenAICompatAsrProvider(
                api_key="sk-test-1234567890",
                max_retries=2,
                transport=_transport_ra0,
                sleep_fn=lambda s: sleeps.append(s),
            )
            res = prov_ra.transcribe(wav, language="zh")
            self.assertEqual(res.text, "ok")
            self.assertEqual(sleeps, [0.0])

            # 4. create_asr_transcriber scrubs secrets in ASR_UNKNOWN_BACKEND error
            with self.assertRaises(AsrError) as cm_unk:
                create_asr_transcriber("sk-1234567890abcdef123456")
            self.assertEqual(cm_unk.exception.code, "ASR_UNKNOWN_BACKEND")
            self.assertNotIn("sk-1234567890abcdef123456", str(cm_unk.exception))


if __name__ == "__main__":
    unittest.main()
