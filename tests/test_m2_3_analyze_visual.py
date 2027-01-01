"""M2-3 unit tests: `knowflow ref analyze-visual <local.mp4>` visual rhythm & VLM analyzer."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest import mock

from backend.cli.main import main as cli_main
from backend.core.telemetry import CostBudgetExceededError, CostGuard
from backend.ref.analyze_account import analyze_account_transcripts
from backend.ref.analyze_visual import (
    HARD_MAX_FRAMES,
    MAX_VLM_RESPONSE_BYTES,
    DevStubVisionClient,
    OpenAICompatVisionClient,
    RefVisualError,
    SampledFrame,
    analyze_visual_video,
    detect_scdet_timestamps,
    extract_sampled_frames,
    plan_sample_timestamps,
)
from backend.ref.manifest import RefManifestError, scan_and_update_manifest
from backend.stages.s2_script_compiler import load_style_profile, resolve_script_style_config


class TestM23AnalyzeVisual(unittest.TestCase):
    def test_01_plan_sample_timestamps_uniform_scdet_and_60_frame_cap(self) -> None:
        # 30-minute video (1800s) with 40 scdet events must stay strictly <= 60 frames
        scdet = [(float(i * 40 + 1.3), 15.0 + (i % 10)) for i in range(40)]
        plan = plan_sample_timestamps(1800.0, interval_s=2.5, max_frames=60, scdet_events=scdet)
        self.assertLessEqual(len(plan), HARD_MAX_FRAMES)
        self.assertTrue(any(src == "uniform" for _, src, _ in plan))
        self.assertTrue(any(src == "scdet" for _, src, _ in plan))
        # Monotonically sorted timestamps
        ts_list = [t for t, _, _ in plan]
        self.assertEqual(ts_list, sorted(ts_list))

        # Short 12s video with 2.5s interval + 2 scdet cuts
        plan_short = plan_sample_timestamps(
            12.0,
            interval_s=2.5,
            max_frames=60,
            scdet_events=[(1.2, 22.0), (4.4, 18.5)],
            scdet_min_gap_s=0.8,
        )
        self.assertTrue(any(src == "scdet" and abs(t - 1.2) < 1e-3 for t, src, _ in plan_short))
        self.assertTrue(any(src == "scdet" and abs(t - 4.4) < 1e-3 for t, src, _ in plan_short))

        # Bounds validation
        with self.assertRaises(RefVisualError):
            plan_sample_timestamps(10.0, max_frames=61)
        with self.assertRaises(RefVisualError):
            plan_sample_timestamps(10.0, interval_s=0.1)

    def test_02_detect_scdet_and_extract_frames_long_edge_and_leading_dash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            vid = base / "-leading_dash.mp4"
            vid.write_bytes(b"fake_mp4")

            scdet_stderr = (
                "[Parsed_metadata_1] frame:10 pts:1000 pts_time:3.200\n"
                "[Parsed_metadata_1] lavfi.scd.mafd=5.12\n"
                "[Parsed_metadata_1] lavfi.scd.score: 18.40 lavfi.scd.time: 3.200\n"
                "[Parsed_metadata_1] lavfi.scd.score: 19.10 lavfi.scd.time: 3.300\n"
                "[Parsed_metadata_1] lavfi.scd.score: 9.50 lavfi.scd.time: 5.000\n"
                "[Parsed_metadata_1] lavfi.scd.score: 25.00\n"
                "[Parsed_metadata_1] lavfi.scd.time: 8.750\n"
            )
            seen_cmds = []

            def _fake_scdet(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                return mock.Mock(returncode=0, stdout="", stderr=scdet_stderr)

            old_cwd = os.getcwd()
            try:
                os.chdir(base)
                with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                    "subprocess.run", side_effect=_fake_scdet
                ):
                    events, warn = detect_scdet_timestamps(Path("-leading_dash.mp4"), threshold=12.0)
            finally:
                os.chdir(old_cwd)

            self.assertIsNone(warn)
            # 3.200 & 3.300 deduped (kept higher score 19.10), 5.000 below threshold 12.0, 8.750 kept
            self.assertEqual(len(events), 2)
            self.assertAlmostEqual(events[0][0], 3.3, places=2)
            self.assertAlmostEqual(events[1][0], 8.75, places=2)
            # Verify resolved path passed to ffmpeg -i (never leading '-')
            i_idx = seen_cmds[0].index("-i")
            self.assertFalse(seen_cmds[0][i_idx + 1].startswith("-"))

            # Verify extract_sampled_frames enforces long edge <= 768px scale filter
            extract_cmds = []

            def _fake_extract(cmd, **kwargs):
                extract_cmds.append(list(cmd))
                Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                "subprocess.run", side_effect=_fake_extract
            ):
                frames = extract_sampled_frames(
                    vid,
                    (base / "frames").mkdir(exist_ok=True) or (base / "frames"),
                    [(0.0, "uniform", None), (3.3, "scdet", 19.1)],
                    max_long_edge=768,
                )
            self.assertEqual(len(frames), 2)
            vf_idx = extract_cmds[0].index("-vf")
            self.assertIn("min(iw,768)", extract_cmds[0][vf_idx + 1])
            self.assertIn("min(ih,768)", extract_cmds[0][vf_idx + 1])

    def test_03_openai_compat_vision_probe_costguard_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpg = Path(td) / "f1.jpg"
            jpg.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
            frame = SampledFrame(index=1, timestamp_s=0.0, source="uniform", path=jpg)

            # 1. Vision probe unsupported (HTTP 400 image unsupported)
            def _unsupported_transport(req, timeout):
                return 400, {}, b'{"error": {"message": "This model does not support image_url vision inputs"}}'

            c_unsup = OpenAICompatVisionClient(
                api_key="sk-test-secret-key-999999",
                base_url="https://api.openai.com/v1",
                model="text-only-model",
                transport=_unsupported_transport,
            )
            probe = c_unsup.probe_vision()
            self.assertFalse(probe.supported)
            self.assertIn("image_url", probe.reason)

            # 2. Vision probe + analyze_frames success with CostGuard (category="vlm")
            calls = []

            def _ok_transport(req, timeout):
                body = json.loads(req.data.decode("utf-8"))
                calls.append(body)
                if len(calls) == 1:
                    resp = {
                        "choices": [{"message": {"content": "OK"}}],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 2},
                    }
                else:
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "estimated_visual_change_s": 2.4,
                                            "dominant_shot_types": ["data_chart", "editorial_card"],
                                            "camera_motion_style": "gentle_ken_burns",
                                            "color_palette_hint": "dark_editorial",
                                            "recommended_primitives": ["data_chart", "editorial_card"],
                                            "pacing_notes": "Fast chart cuts every ~2.4s.",
                                        }
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 600, "completion_tokens": 90},
                    }
                return 200, {}, json.dumps(resp).encode("utf-8")

            guard = CostGuard(max_cost_usd=0.05)
            c_ok = OpenAICompatVisionClient(
                api_key="sk-test-secret-key-999999",
                base_url="https://api.openai.com/v1",
                model="gpt-4o-mini",
                transport=_ok_transport,
            )
            p_res = c_ok.probe_vision(cost_guard=guard)
            self.assertTrue(p_res.supported)
            v_out = c_ok.analyze_frames(
                [frame],
                duration_s=15.0,
                scdet_events=[(2.4, 20.0)],
                transcript_segments=[{"start_ms": 0, "end_ms": 3000, "text": "测试台词"}],
                cost_guard=guard,
            )
            self.assertAlmostEqual(v_out.estimated_visual_change_s, 2.4, places=2)
            self.assertEqual(len(guard.entries), 2)
            self.assertTrue(all(e.category == "vlm" for e in guard.entries))

            # 3. Tight CostGuard blocks before sending frames
            tight_guard = CostGuard(max_cost_usd=0.00001)
            with self.assertRaises(CostBudgetExceededError):
                c_ok.analyze_frames(
                    [frame],
                    duration_s=15.0,
                    scdet_events=[],
                    transcript_segments=[],
                    cost_guard=tight_guard,
                )

            # 4. Unsafe SSRF endpoint & control chars in model rejected
            with self.assertRaises(RefVisualError) as ctx_ssrf:
                OpenAICompatVisionClient(api_key="sk-x", base_url="http://169.254.169.254/latest")
            self.assertEqual(ctx_ssrf.exception.code, "VLM_UNSAFE_ENDPOINT")
            with self.assertRaises(RefVisualError):
                OpenAICompatVisionClient(api_key="sk-x", model="gpt-4o\r\nX-Injected: 1")

            # 5. Secret scrubbed on HTTP error
            def _err_transport(req, timeout):
                return 401, {}, b"Unauthorized for key sk-test-secret-key-999999"

            c_err = OpenAICompatVisionClient(
                api_key="sk-test-secret-key-999999",
                base_url="https://api.openai.com/v1",
                transport=_err_transport,
            )
            with self.assertRaises(RefVisualError) as ctx_err:
                c_err.probe_vision()
            self.assertNotIn("sk-test-secret-key-999999", ctx_err.exception.message)

            # 6. Oversized > 32 MiB HTTP response blocked in _default_transport
            fake_resp = mock.MagicMock()
            fake_resp.status = 200
            fake_resp.headers = {}
            fake_resp.read.return_value = b"x" * (MAX_VLM_RESPONSE_BYTES + 1)
            fake_resp.__enter__.return_value = fake_resp
            fake_opener = mock.MagicMock()
            fake_opener.open.return_value = fake_resp
            c_oom = OpenAICompatVisionClient(api_key="sk-x", base_url="https://api.openai.com/v1")
            with mock.patch("backend.ref.analyze_visual.validate_asr_endpoint_url"), mock.patch(
                "urllib.request.build_opener", return_value=fake_opener
            ):
                with self.assertRaises(RefVisualError) as ctx_oom:
                    c_oom.probe_vision()
            self.assertEqual(ctx_oom.exception.code, "VLM_RESPONSE_TOO_LARGE")

    def test_04_end_to_end_clamp_3_5s_and_stage2_style_profile_integration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # First generate writing_style.yaml from M2-2 into the same --style-profile directory
            tdir = base / "transcripts"
            tdir.mkdir()
            (tdir / "ep1.txt").write_text(
                "为什么90%的人都误解了这个经济学规律？根据2025年统计，通胀率下降了12%。",
                encoding="utf-8",
            )
            profile_dir = base / "style_profile"
            analyze_account_transcripts(tdir, output_dir=profile_dir, profile_name="econ_ref")

            # Prepare video + optional transcript.json
            vid = base / "benchmark_ref.mp4"
            vid.write_bytes(b"fake_mp4_content")
            tjson = base / "transcript.json"
            tjson.write_text(
                json.dumps(
                    {
                        "segments": [
                            {"start_ms": 0, "end_ms": 3000, "text": "开场钩子"},
                            {"start_ms": 3000, "end_ms": 8000, "text": "核心数据"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            def _fake_subproc(cmd, **kwargs):
                exe = Path(cmd[0]).name
                if exe == "ffprobe":
                    return mock.Mock(returncode=0, stdout="20.0\n", stderr="")
                if "-f" in cmd and "null" in cmd:
                    return mock.Mock(
                        returncode=0,
                        stdout="",
                        stderr="[Parsed_metadata_1] lavfi.scd.score: 21.5 lavfi.scd.time: 2.200\n"
                        "[Parsed_metadata_1] lavfi.scd.score: 19.0 lavfi.scd.time: 4.400\n",
                    )
                Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"), mock.patch(
                "subprocess.run", side_effect=_fake_subproc
            ):
                res = analyze_visual_video(
                    vid,
                    output_dir=profile_dir,
                    transcript_path=tjson,
                    profile_name="econ_ref",
                    vlm_client=DevStubVisionClient(fixed_visual_change_s=2.2),
                    keep_frames=True,
                )

            # Raw 2.2s preserved AND clamped to 3.5s with RHYTHM_CLAMPED_TO_FLOOR warning
            self.assertAlmostEqual(res.estimated_visual_change_s, 2.2, places=2)
            self.assertAlmostEqual(res.clamped_visual_change_s, 3.5, places=2)
            self.assertTrue(res.rhythm_clamped_to_floor)
            self.assertTrue(any("RHYTHM_CLAMPED_TO_FLOOR" in w for w in res.warnings))
            self.assertTrue(res.visual_rhythm_path.is_file())
            self.assertTrue(res.visual_analysis_path.is_file())
            self.assertIsNotNone(res.kept_frames_dir)
            self.assertEqual(len(list(res.kept_frames_dir.glob("*.jpg"))), res.frame_count)

            # Verify Stage-2 seamless injection with BOTH PyYAML and stdlib fallback -> ZERO DERIVED_FIELD_IGNORED
            for disable_yaml in (False, True):
                ctx = mock.patch.dict("sys.modules", {"yaml": None}) if disable_yaml else nullcontext()
                with ctx:
                    loaded = load_style_profile(profile_dir)
                    self.assertNotIn("effective_visual_change_s", loaded)
                    resolved = resolve_script_style_config(profile_dir=profile_dir)
                    self.assertAlmostEqual(resolved.estimated_visual_change_s, 2.2, places=2)
                    self.assertAlmostEqual(resolved.effective_visual_change_s, 3.5, places=2)
                    self.assertTrue(resolved.rhythm_clamped_to_floor)
                    self.assertTrue(any("RHYTHM_CLAMPED_TO_FLOOR" in w for w in resolved.warnings))
                    self.assertFalse(any("DERIVED_FIELD_IGNORED" in w for w in resolved.warnings))

    def test_05_fail_fast_zero_ffmpeg_zero_orphans_manifest_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            vid = base / "clip.mp4"
            vid.write_bytes(b"fake_mp4")

            subproc_calls = 0

            def _counting_subproc(cmd, **kwargs):
                nonlocal subproc_calls
                subproc_calls += 1
                exe = Path(cmd[0]).name
                if exe == "ffprobe":
                    return mock.Mock(returncode=0, stdout="10.0\n", stderr="")
                if "-f" in cmd and "null" in cmd:
                    return mock.Mock(returncode=0, stdout="", stderr="")
                Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"), mock.patch(
                "subprocess.run", side_effect=_counting_subproc
            ):
                # 1. prod=True + dev_stub -> zero FFmpeg, zero orphan dir/files
                out_prod = base / "out_prod"
                with self.assertRaises(RefVisualError) as ctx1:
                    analyze_visual_video(vid, output_dir=out_prod, vlm_backend="dev_stub", prod=True, keep_frames=True)
                self.assertEqual(ctx1.exception.code, "DEV_VLM_FORBIDDEN_IN_PROD")
                self.assertEqual(subproc_calls, 0)
                self.assertFalse(out_prod.exists())

                # 2. Unsupported Vision probe -> fails BEFORE heavy FFmpeg scdet/frame extraction
                out_unsup = base / "out_unsup"
                with (
                    mock.patch("backend.ref.analyze_visual.shutil.which", return_value="/usr/bin/ffmpeg"),
                    mock.patch("backend.ref.analyze_visual.probe_video_duration_s", return_value=10.0),
                    self.assertRaises(RefVisualError) as ctx2,
                ):
                    analyze_visual_video(
                        vid,
                        output_dir=out_unsup,
                        vlm_client=DevStubVisionClient(probe_supported=False),
                    )
                self.assertEqual(ctx2.exception.code, "REF_VISION_UNSUPPORTED")
                self.assertEqual(subproc_calls, 0)
                self.assertFalse(out_unsup.exists())

                # 3. Missing manifest / bad item_id -> zero FFmpeg
                with self.assertRaises(RefManifestError) as ctx3:
                    analyze_visual_video(
                        vid,
                        output_dir=base / "out_bad_manifest",
                        vlm_backend="dev_stub",
                        manifest_path=base / "missing.json",
                    )
                self.assertEqual(ctx3.exception.code, "REF_MANIFEST_NOT_FOUND")
                self.assertEqual(subproc_calls, 0)

                # 4. Pre-existing dir at visual_rhythm.yaml -> zero FFmpeg & structured CLI JSON error
                out_col = base / "out_col"
                (out_col / "visual_rhythm.yaml").mkdir(parents=True)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "ref",
                            "analyze-visual",
                            str(vid),
                            "--output-dir",
                            str(out_col),
                            "--vlm-backend",
                            "dev_stub",
                            "--json",
                        ]
                    )
                self.assertEqual(rc, 1)
                err_payload = json.loads(buf.getvalue())
                self.assertFalse(err_payload["ok"])
                self.assertEqual(err_payload["error_code"], "REF_INVALID_OUTPUT_PATH")
                self.assertEqual(subproc_calls, 0)

                # 5. CLI happy path with manifest update
                mat_dir = base / "materials"
                mat_dir.mkdir()
                mat_vid = mat_dir / "ref01.mp4"
                mat_vid.write_bytes(b"fake_mp4")
                m_res = scan_and_update_manifest(mat_dir)

                out_ok = mat_dir / "ref01_visual"
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(
                        [
                            "ref",
                            "analyze-visual",
                            str(mat_vid),
                            "--output-dir",
                            str(out_ok),
                            "--vlm-backend",
                            "dev_stub",
                            "--manifest",
                            str(m_res.manifest_path),
                            "--json",
                        ]
                    )
                self.assertEqual(rc2, 0)
                ok_payload = json.loads(buf2.getvalue())
                self.assertTrue(ok_payload["ok"])
                self.assertTrue(ok_payload["manifest_updated"])
                self.assertGreaterEqual(ok_payload["frame_count"], 1)




    def test_round1_regressions(self) -> None:
        # 1. P1: CRLF / control chars in api_key rejected at init
        with self.assertRaises(RefVisualError) as ctx_key:
            OpenAICompatVisionClient(
                api_key="sk-test\r\nX-Injected: evil",
                base_url="https://api.openai.com/v1",
                max_retries=0,
            )
        self.assertEqual(ctx_key.exception.code, "REF_INVALID_ARGUMENT")

        # 2. P2: allow_local_http=False respected on loopback; allow_local_http=True doesn't bypass remote API key
        with self.assertRaises(RefVisualError) as ctx_local:
            OpenAICompatVisionClient(
                api_key="",
                base_url="http://127.0.0.1:8080/v1",
                allow_local_http=False,
            )
        self.assertEqual(ctx_local.exception.code, "VLM_UNSAFE_ENDPOINT")

        c_remote = OpenAICompatVisionClient(
            api_key="",
            base_url="https://api.openai.com/v1",
            allow_local_http=True,
            transport=lambda r, t: (200, {}, b'{"choices":[{"message":{"content":"OK"}}]}'),
            max_retries=0,
        )
        with self.assertRaises(RefVisualError) as ctx_rem:
            c_remote.probe_vision()
        self.assertEqual(ctx_rem.exception.code, "VLM_API_KEY_MISSING")

        # 3. P2/P3: malformed transcript segment timestamps fail-fast before probe/FFmpeg
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "sample.mp4"
            vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            for bad_seg in (
                {"start_ms": "bad", "end_ms": 1000, "text": "x"},
                {"start_ms": None, "end_ms": 1000, "text": "x"},
                {"start_ms": True, "end_ms": 1000, "text": "x"},
                {"start_ms": -5, "end_ms": 1000, "text": "x"},
            ):
                tr = root / "transcript.json"
                tr.write_text(json.dumps({"segments": [bad_seg]}), encoding="utf-8")
                out_dir = root / "out_bad_tr"
                with self.assertRaises(RefVisualError) as ctx_tr:
                    analyze_visual_video(
                        vid,
                        output_dir=out_dir,
                        transcript_path=tr,
                        vlm_backend="dev_stub",
                    )
                self.assertEqual(ctx_tr.exception.code, "REF_TRANSCRIPT_INVALID")
                self.assertFalse(out_dir.exists())

            # 4. P2: inner frames/ dir collision leaves zero orphan visual_rhythm.yaml / visual_analysis.json
            out_col = root / "out_frames_col"
            (out_col / "frames" / "frame_001_uniform_0ms.jpg").mkdir(parents=True)

            def _fake_extract(video_path, tmpdir, plan, max_long_edge=768):
                fp = Path(tmpdir) / "frame_001_uniform_0ms.jpg"
                fp.write_bytes(b"\xff\xd8\xff\xd9")
                return [SampledFrame(index=1, timestamp_s=0.0, path=fp, source="uniform", scdet_score=None)]

            with (
                mock.patch("backend.ref.analyze_visual.probe_video_duration_s", return_value=3.0),
                mock.patch("backend.ref.analyze_visual.detect_scdet_timestamps", return_value=([], None)),
                mock.patch("backend.ref.analyze_visual.extract_sampled_frames", side_effect=_fake_extract),
                self.assertRaises(RefVisualError) as ctx_col,
            ):
                analyze_visual_video(
                    vid,
                    output_dir=out_col,
                    vlm_backend="dev_stub",
                    keep_frames=True,
                )
            self.assertEqual(ctx_col.exception.code, "REF_INVALID_OUTPUT_PATH")
            self.assertFalse((out_col / "visual_rhythm.yaml").exists())
            self.assertFalse((out_col / "visual_analysis.json").exists())




    def test_round2_regressions(self) -> None:
        # 1. P2: non-string base_url and model raise RefVisualError (not AttributeError)
        with self.assertRaises(RefVisualError) as ctx_b:
            OpenAICompatVisionClient(api_key="sk-test", base_url=12345)  # type: ignore[arg-type]
        self.assertEqual(ctx_b.exception.code, "REF_INVALID_ARGUMENT")

        with self.assertRaises(RefVisualError) as ctx_m:
            OpenAICompatVisionClient(api_key="sk-test", model=123)  # type: ignore[arg-type]
        self.assertEqual(ctx_m.exception.code, "REF_INVALID_ARGUMENT")

        # 2. P2: non-string message.content & negative float usage rejected
        for bad_body in (
            b'{"choices":[{"message":{"content":[{"type":"text","text":"hi"}]}}]}',
            b'{"choices":[{"message":{"content":123}}]}',
            b'{"choices":[{"message":{"content":"OK"}}],"usage":{"prompt_tokens":-0.5,"completion_tokens":5}}',
        ):
            c_bad = OpenAICompatVisionClient(
                api_key="sk-test",
                base_url="https://api.openai.com/v1",
                transport=lambda r, t, b=bad_body: (200, {}, b),
                max_retries=0,
            )
            with self.assertRaises(RefVisualError) as ctx_j:
                c_bad._post_chat([{"role": "user", "content": "hi"}], max_tokens=16, operation="t", estimated_in_tokens=10)
            self.assertEqual(ctx_j.exception.code, "VLM_RESPONSE_INVALID_JSON")

        # 3. P3: Retry-After honored on HTTP 503
        slept = []
        calls = {"n": 0}
        def _t503(req, timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                return (503, {"retry-after": "7"}, b"busy")
            return (200, {}, b'{"choices":[{"message":{"content":"OK"}}]}')
        c_503 = OpenAICompatVisionClient(
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            transport=_t503,
            sleep_fn=slept.append,
            max_retries=1,
        )
        c_503.probe_vision()
        self.assertEqual(slept, [7.0])

        # 4. P3: non-string VLM metadata falls back to defaults (no str() coercion)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fp = root / "f1.jpg"
            fp.write_bytes(b"\xff\xd8\xff\xd9")
            body = json.dumps({
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "estimated_visual_change_s": 5.0,
                            "camera_motion_style": 123,
                            "color_palette_hint": ["bad"],
                            "pacing_notes": True,
                        })
                    }
                }]
            }).encode("utf-8")
            c_meta = OpenAICompatVisionClient(
                api_key="sk-test",
                base_url="https://api.openai.com/v1",
                transport=lambda r, t: (200, {}, body),
                max_retries=0,
            )
            out_meta = c_meta.analyze_frames(
                [SampledFrame(index=1, timestamp_s=0.0, path=fp, source="uniform", scdet_score=None)],
                duration_s=10.0,
                scdet_events=[],
                transcript_segments=[],
            )
            self.assertEqual(out_meta.camera_motion_style, "mostly_static_slides")
            self.assertEqual(out_meta.color_palette_hint, "neutral_editorial")
            self.assertEqual(out_meta.pacing_notes, "")

            # 5. P1: output_path collisions (visual_analysis.json, .knowflow_ref.lock, frames) fail-fast
            vid = root / "sample.mp4"
            vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            out_base = root / "out_col"
            for bad_out, kf in (
                (out_base / "visual_analysis.json", False),
                (out_base / ".knowflow_ref.lock", False),
                (out_base / "frames", True),
            ):
                with self.assertRaises(RefVisualError) as ctx_c:
                    analyze_visual_video(vid, output_path=bad_out, vlm_backend="dev_stub", keep_frames=kf)
                self.assertEqual(ctx_c.exception.code, "REF_INVALID_OUTPUT_PATH")
                self.assertFalse(out_base.exists())

            # 6. P1: pre-existing symlink or colliding dir inside frames/ fails fast BEFORE probe_vision / FFmpeg
            out_fr = root / "out_fr_pre"
            (out_fr / "frames").mkdir(parents=True)
            victim = root / "victim.jpg"
            victim.write_bytes(b"secret")
            (out_fr / "frames" / "frame_001_uniform_0ms.jpg").symlink_to(victim)

            probe_calls = {"n": 0}
            class _SpyClient(DevStubVisionClient):
                def probe_vision(self, *, cost_guard=None):
                    probe_calls["n"] += 1
                    return super().probe_vision(cost_guard=cost_guard)

            with self.assertRaises(RefVisualError) as ctx_sym:
                analyze_visual_video(vid, output_dir=out_fr, vlm_client=_SpyClient(), keep_frames=True)
            self.assertEqual(ctx_sym.exception.code, "REF_SYMLINK_FORBIDDEN")
            self.assertEqual(probe_calls["n"], 0)

            # 7. P2: end_ms < start_ms rejected fail-fast
            tr_back = root / "backwards.json"
            tr_back.write_text(json.dumps({"segments": [{"start_ms": 5000, "end_ms": 1000, "text": "x"}]}), encoding="utf-8")
            with self.assertRaises(RefVisualError) as ctx_bk:
                analyze_visual_video(vid, output_dir=root / "out_bk", transcript_path=tr_back, vlm_client=_SpyClient())
            self.assertEqual(ctx_bk.exception.code, "REF_TRANSCRIPT_INVALID")
            self.assertEqual(probe_calls["n"], 0)




    def test_round3_regressions(self) -> None:
        # 1. P2: trailing CR/LF in model or base_url rejected (not silently stripped)
        with self.assertRaises(RefVisualError) as ctx_m:
            OpenAICompatVisionClient(api_key="sk-test", model="gpt-4o-mini\r\n")
        self.assertEqual(ctx_m.exception.code, "REF_INVALID_ARGUMENT")

        with self.assertRaises(RefVisualError) as ctx_b:
            OpenAICompatVisionClient(api_key="sk-test", base_url="https://api.openai.com/v1\r\n")
        self.assertEqual(ctx_b.exception.code, "VLM_UNSAFE_ENDPOINT")

        # 2. P3: trailing-dot localhost. treated as loopback
        c_dot = OpenAICompatVisionClient(
            api_key="",
            base_url="http://localhost.:11434/v1",
            allow_local_http=True,
        )
        self.assertTrue(c_dot._is_loopback)

        # 3. P1: PermissionError / OSError in frames_dest.iterdir() preflight becomes REF_OUTPUT_IO_ERROR
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "sample.mp4"
            vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            out_dir = root / "out_perm"
            frames_dir = out_dir / "frames"
            frames_dir.mkdir(parents=True)
            with mock.patch("pathlib.Path.iterdir", side_effect=PermissionError(13, "Permission denied", str(frames_dir))):
                with self.assertRaises(RefVisualError) as ctx_p:
                    analyze_visual_video(vid, output_dir=out_dir, vlm_backend="dev_stub", keep_frames=True)
            self.assertEqual(ctx_p.exception.code, "REF_OUTPUT_IO_ERROR")

            # 4. P2: PermissionError on video_path stat/symlink becomes REF_INPUT_IO_ERROR
            with mock.patch("backend.ref.analyze_visual._check_path_and_ancestors_not_symlink", side_effect=PermissionError(13, "Permission denied", str(vid))):
                with self.assertRaises(RefVisualError) as ctx_vperm:
                    analyze_visual_video(vid, output_dir=root / "out_vperm", vlm_backend="dev_stub")
            self.assertEqual(ctx_vperm.exception.code, "REF_INPUT_IO_ERROR")





    def test_external_review_stale_frames_cleanup_and_raw_decode_json(self) -> None:
        # 1. VLM JSON wrapped with leading/trailing text containing curly braces
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fp = root / "f1.jpg"
            fp.write_bytes(b"\xff\xd8\xff\xd9")
            wrapped_content = (
                "Intro {not-json} prefix:\n"
                "```json\n"
                '{"estimated_visual_change_s": 4.4, "dominant_shot_types": ["data_chart"]}\n'
                "```\n"
                "Note: unit is {seconds} and threshold is {3.5}."
            )
            body = json.dumps({"choices": [{"message": {"content": wrapped_content}}]}).encode("utf-8")
            client = OpenAICompatVisionClient(
                api_key="sk-test",
                base_url="https://api.openai.com/v1",
                transport=lambda r, t: (200, {}, body),
                max_retries=0,
            )
            out = client.analyze_frames(
                [SampledFrame(index=1, timestamp_s=0.0, path=fp, source="uniform", scdet_score=None)],
                duration_s=10.0,
                scdet_events=[],
                transcript_segments=[],
            )
            self.assertEqual(out.estimated_visual_change_s, 4.4)
            self.assertEqual(out.dominant_shot_types, ["data_chart"])

            # 2. keep_frames=True re-run cleans stale frame_*.jpg while preserving non-frame user files
            vid = root / "sample.mp4"
            vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            out_dir = root / "out_rerun"
            frames_dir = out_dir / "frames"
            frames_dir.mkdir(parents=True)
            (frames_dir / "frame_001_uniform_0ms.jpg").write_bytes(b"old1")
            (frames_dir / "frame_002_uniform_2500ms.jpg").write_bytes(b"old2")
            (frames_dir / "frame_003_scdet_4100ms.jpg").write_bytes(b"old3")
            (frames_dir / "README.txt").write_text("keep me", encoding="utf-8")

            def _fake_extract_1(video_path, tmpdir, plan, max_long_edge=768):
                nf = Path(tmpdir) / "frame_001_uniform_0ms.jpg"
                nf.write_bytes(b"new1")
                return [SampledFrame(index=1, timestamp_s=0.0, path=nf, source="uniform", scdet_score=None)]

            with (
                mock.patch("backend.ref.analyze_visual.probe_video_duration_s", return_value=3.0),
                mock.patch("backend.ref.analyze_visual.detect_scdet_timestamps", return_value=([], None)),
                mock.patch("backend.ref.analyze_visual.extract_sampled_frames", side_effect=_fake_extract_1),
            ):
                analyze_visual_video(vid, output_dir=out_dir, vlm_backend="dev_stub", keep_frames=True, max_frames=1)

            remaining = sorted(p.name for p in frames_dir.iterdir())
            self.assertEqual(remaining, ["README.txt", "frame_001_uniform_0ms.jpg"])
            self.assertEqual((frames_dir / "frame_001_uniform_0ms.jpg").read_bytes(), b"new1")




    def test_external_review_batch2_probe_order_and_url_query_fragment(self) -> None:
        # 1. P2: base_url with query or fragment rejected with VLM_UNSAFE_ENDPOINT
        for bad_url in (
            "https://api.openai.com/v1?foo=bar",
            "https://api.openai.com/v1#frag",
            "https://api.openai.com/v1?foo=bar#frag",
        ):
            with self.assertRaises(RefVisualError) as ctx_u:
                OpenAICompatVisionClient(api_key="sk-test-123456", base_url=bad_url)
            self.assertEqual(ctx_u.exception.code, "VLM_UNSAFE_ENDPOINT")

        # 2. P2: corrupt video & missing ffmpeg/ffprobe fail BEFORE client.probe_vision() (probe_calls == 0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corrupt = root / "corrupt.mp4"
            corrupt.write_bytes(b"NOT_A_VALID_MP4_FILE")

            probe_calls = {"n": 0}

            class _CountingClient(DevStubVisionClient):
                def probe_vision(self, *, cost_guard=None):
                    probe_calls["n"] += 1
                    return super().probe_vision(cost_guard=cost_guard)

            # Corrupt file -> REF_VIDEO_PROBE_FAILED with probe_calls == 0
            with self.assertRaises(RefVisualError) as ctx_corrupt:
                analyze_visual_video(corrupt, output_dir=root / "out_c", vlm_client=_CountingClient())
            self.assertEqual(ctx_corrupt.exception.code, "REF_VIDEO_PROBE_FAILED")
            self.assertEqual(probe_calls["n"], 0)

            # Missing ffmpeg -> REF_FFMPEG_MISSING with probe_calls == 0
            with (
                mock.patch("backend.ref.analyze_visual.shutil.which", return_value=None),
                self.assertRaises(RefVisualError) as ctx_no_ff,
            ):
                analyze_visual_video(corrupt, output_dir=root / "out_ff", vlm_client=_CountingClient())
            self.assertEqual(ctx_no_ff.exception.code, "REF_FFMPEG_MISSING")
            self.assertEqual(probe_calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
