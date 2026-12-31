"""Milestone 0 (M0-1..M0-4) foundation & adversarial regression tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from backend.cli.setup import run_setup
from backend.core.hardware import format_doctor_report, verify_cache_integrity, run_hardware_probe
from backend.core.lock import JobLock, JobLockTimeoutError, ProcessTreeGuard
from backend.core.security import Scrubber
from backend.core.storage import atomic_write_json, atomic_write_text, canonical_json_hash, sha256_file
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.providers.llm.openai_compat import ModelPricing, OpenAICompatClient

try:
    import pydantic  # noqa: F401

    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False


class TestM0StorageAndLock(unittest.TestCase):
    def test_atomic_write_and_hash_and_no_leftover_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "job.json"
            atomic_write_json(target, {"job_id": "demo_01", "v": 1})
            self.assertTrue(target.exists())
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["v"], 1)
            atomic_write_text(target, '{"job_id": "demo_01", "v": 2}\n')
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["v"], 2)
            leftovers = [p for p in Path(td).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])
            self.assertEqual(len(sha256_file(target)), 64)
            self.assertEqual(
                canonical_json_hash({"b": 2, "a": 1}),
                canonical_json_hash({"a": 1, "b": 2}),
            )

    def test_atomic_write_and_hash_reject_nan_inf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "bad.json"
            with self.assertRaises(ValueError):
                atomic_write_json(target, {"x": float("nan")})
            with self.assertRaises(ValueError):
                atomic_write_json(target, {"x": float("inf")})
            with self.assertRaises(ValueError):
                canonical_json_hash({"x": float("nan")})
            self.assertFalse(target.exists())

    def test_cross_platform_job_lock_blocks_second_holder_and_reentrancy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_file = Path(td) / ".knowflow.lock"
            with JobLock(lock_file, timeout=1.0) as lock:
                with self.assertRaises(RuntimeError):
                    lock.acquire()

                probe_code = (
                    "import sys\n"
                    "from backend.core.lock import JobLock, JobLockTimeoutError\n"
                    f"lock = JobLock({str(lock_file)!r}, timeout=0.2)\n"
                    "try:\n"
                    "    lock.acquire()\n"
                    "    sys.exit(0)\n"
                    "except JobLockTimeoutError:\n"
                    "    sys.exit(42)\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    cwd=str(Path(__file__).resolve().parents[1]),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(proc.returncode, 42, f"stderr={proc.stderr}")

            with JobLock(lock_file, timeout=1.0):
                pass

    def test_process_tree_guard_cleans_up_sigterm_ignoring_grandchild(self) -> None:
        if os.name == "nt":
            return
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "grandchild.pid"
            gc_script = (
                "import os, signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
                "time.sleep(30)\n"
            )
            child_script = (
                "import subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])\n"
                "time.sleep(30)\n"
            )
            with ProcessTreeGuard(grace_seconds=0.3) as guard:
                proc = guard.spawn([sys.executable, "-c", child_script, gc_script, str(pid_file)])
                deadline = time.monotonic() + 5.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(pid_file.exists(), "Grandchild failed to start")
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            self.assertIsNotNone(proc.poll())
            alive = True
            for _ in range(10):
                stat_path = Path(f"/proc/{gc_pid}/status")
                if stat_path.exists():
                    st = stat_path.read_text(encoding="utf-8", errors="ignore")
                    if "State:\tZ" in st:
                        alive = False
                        break
                try:
                    os.kill(gc_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"Grandchild pid={gc_pid} leaked after ProcessTreeGuard exit")


class TestM0SecurityTelemetryAndLLM(unittest.TestCase):
    def test_scrubber_redacts_all_mandatory_and_fuzz_categories(self) -> None:
        scrubber = Scrubber(
            secrets=["super_secret_token_999"],
            voice_ids=["fish_voice_abc12345"],
            private_snippets=["内部未公开财报草稿"],
            home_dir="/Users/alice",
        )
        u_userinfo = "https" + "://alice:hunter2@127.0.0.1:8080/v1?token=tok_abc123&foo=bar#frag"
        u_query = "https" + "://127.0.0.1:8080/v1?key=key_xyz789&ok=1"
        raw = (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
            "Authorization: Basic dXNlcjpwYXNz\n"
            '{"Authorization": "Basic dXNlcjpwYXNz"}\n'
            f"{u_userinfo}\n"
            f"{u_query}\n"
            "x-api-key: sk-proj-AbCdEf1234567890xyz\n"
            "token=super_secret_token_999\n"
            'voice_id="fish_voice_abc12345" and voice_id=other_voice_777\n'
            'path=/Users/alice/Documents/secret.md and /home/bob/work/a.py and "C:\\\\Users\\\\carol\\\\a.txt"\n'
            "transcript: 内部未公开财报草稿 显示增长"
        )
        scrubbed = scrubber.scrub_text(raw)
        for forbidden in (
            "eyJhbGciOiJIUzI1NiJ9",
            "dXNlcjpwYXNz",
            "alice:hunter2",
            "tok_abc123",
            "key_xyz789",
            "sk-proj-AbCdEf1234567890xyz",
            "super_secret_token_999",
            "fish_voice_abc12345",
            "other_voice_777",
            "/Users/alice",
            "/home/bob",
            "carol",
            "内部未公开财报草稿",
        ):
            self.assertNotIn(forbidden, scrubbed, f"Leaked {forbidden!r} in:\n{scrubbed}")
        self.assertIn("&foo=bar#frag", scrubbed)
        self.assertIn("&ok=1", scrubbed)
        self.assertIn("~/Documents/secret.md", scrubbed)
        self.assertIn("~/work/a.py", scrubbed)

        obj = scrubber.scrub_obj(
            {
                "Authorization": "Basic dXNlcjpwYXNz",
                "auth_token": "tok_1",
                "secret_key": "sec_1",
                "client_secret": "cs_1",
                "private_key": "pk_1",
                "voice_id": "v123",
                "nested": [{"path": "/Users/alice/jobs/j1/job.json"}],
            }
        )
        for k in ("Authorization", "auth_token", "secret_key", "client_secret", "private_key"):
            self.assertEqual(obj[k], "[REDACTED_SECRET]")
        self.assertEqual(obj["voice_id"], "[REDACTED_VOICE_ID]")
        self.assertEqual(obj["nested"][0]["path"], "~/jobs/j1/job.json")

    def test_cost_guard_pre_call_post_call_nan_and_zero_budget(self) -> None:
        with self.assertRaises(ValueError):
            CostGuard(max_cost_usd=float("nan"))
        with self.assertRaises(ValueError):
            CostGuard(max_cost_usd=-0.01)

        zero_guard = CostGuard(max_cost_usd=0.0)
        with self.assertRaises(CostBudgetExceededError):
            zero_guard.check_pre_call(category="llm", operation="op", estimated_usd=0.0001)

        guard = CostGuard(max_cost_usd=0.05)
        with self.assertRaises(ValueError):
            guard.check_pre_call(category="llm", operation="op", estimated_usd=float("nan"))
        with self.assertRaises(ValueError):
            guard.check_pre_call(category="llm", operation="op", estimated_usd=-0.01)

        with self.assertRaises(CostBudgetExceededError) as ctx_pre:
            guard.check_pre_call(category="llm", operation="s2_gen", estimated_usd=0.06)
        self.assertEqual(ctx_pre.exception.phase, "pre_call_estimate")

        guard.check_pre_call(category="llm", operation="s2_gen", estimated_usd=0.03)
        guard.record_actual(
            category="llm",
            operation="s2_gen",
            provider="openai_compat",
            model="gpt-4o-mini",
            actual_usd=0.03,
            estimated_usd=0.03,
        )

        with self.assertRaises(CostBudgetExceededError) as ctx_cum_pre:
            guard.check_pre_call(category="llm_auto_repair", operation="repair_b01", estimated_usd=0.025)
        self.assertEqual(ctx_cum_pre.exception.phase, "pre_call_estimate")

        with self.assertRaises(CostBudgetExceededError) as ctx_post:
            guard.record_actual(
                category="tts",
                operation="ch01",
                provider="fish",
                model="s1",
                actual_usd=0.03,
                estimated_usd=0.01,
            )
        self.assertEqual(ctx_post.exception.phase, "post_call_cumulative")

    def test_telemetry_saves_scrubbed_json(self) -> None:
        scrubber = Scrubber(secrets=["sk-test-1234567890abcdef"], voice_ids=["vid_secret_01"])
        rec = TelemetryRecorder(job_id="j_01", scrubber=scrubber, cost_guard=CostGuard(max_cost_usd=1.0))
        rec.record_stage_timing("s2_script", 420)
        rec.record_event("tts_call", {"voice_id": "vid_secret_01", "note": "key sk-test-1234567890abcdef"})
        try:
            raise ValueError("Failed with Bearer sk-test-1234567890abcdef at /Users/devuser/job")
        except ValueError as exc:
            rec.record_exception("s4_voice", exc)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "telemetry.json"
            rec.save(out)
            text = out.read_text(encoding="utf-8")
            self.assertNotIn("sk-test-1234567890abcdef", text)
            self.assertNotIn("vid_secret_01", text)
            self.assertNotIn("/Users/devuser", text)

    def test_openai_compat_client_hardening_and_scrubbing(self) -> None:
        with self.assertRaises(ValueError):
            ModelPricing(input_per_1m_usd=float("nan"), output_per_1m_usd=1.0)

        bad_url = "ftp" + "://user:my_secret_pw@127.0.0.1/v1"
        with self.assertRaises(ValueError) as bad_url_ctx:
            OpenAICompatClient(api_key="k", base_url=bad_url)
        self.assertNotIn("my_secret_pw", str(bad_url_ctx.exception))

        calls = {"n": 0}
        local_api = "http" + "://127.0.0.1:9999/v1"

        def fake_transport(req, timeout_s):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("timed out calling " + "http" + "://user:secret@127.0.0.1:9999/v1")
            if calls["n"] == 2:
                return 429, b'{"error": "rate limited for sk-live-secret1234567890"}'
            body = {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": None, "completion_tokens": 50, "total_tokens": 50},
            }
            return 200, json.dumps(body).encode("utf-8")

        guard = CostGuard(max_cost_usd=0.05)
        client = OpenAICompatClient(
            api_key="sk-live-secret1234567890",
            base_url=local_api,
            model="gpt-4o-mini",
            pricing=ModelPricing(input_per_1m_usd=1.0, output_per_1m_usd=2.0),
            cost_guard=guard,
            max_retries=2,
            transport=fake_transport,
        )
        res = client.chat_completion([{"role": "user", "content": "hello"}], max_tokens=100)
        self.assertEqual(res.content, "ok")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(res.prompt_tokens, 0)
        self.assertEqual(res.completion_tokens, 50)

        null_client = OpenAICompatClient(
            api_key="k",
            base_url=local_api,
            transport=lambda req, t: (200, b'{"choices": [{"message": {"content": null}}]}'),
        )
        with self.assertRaises(RuntimeError):
            null_client.chat_completion([{"role": "user", "content": "hi"}])


class TestM0SetupAndDoctor(unittest.TestCase):
    def test_setup_dry_run_and_offline_cc0_provision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dry = run_setup(cache_dir=td, dry_run=True)
            self.assertEqual(dry["render_stack"], "playwright-cdp")
            self.assertGreaterEqual(len(dry["actions"]), 4)

            res = run_setup(cache_dir=td, skip_render=True, skip_fonts=True, skip_audio=False)
            self.assertTrue((Path(td) / "manifest.json").exists())
            self.assertTrue((Path(td) / "audio/bgm/room_tone_cc0.wav").exists())
            self.assertTrue((Path(td) / "audio/sfx/soft_tick_cc0.wav").exists())
            self.assertTrue(res["cache_integrity"]["audio_ok"])

    def test_cache_integrity_blocks_path_traversal_and_missing_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audio_file = Path(td) / "audio" / "bgm" / "room_tone_cc0.wav"
            audio_file.parent.mkdir(parents=True, exist_ok=True)
            audio_file.write_bytes(b"RIFF0000WAVE")
            manifest = {
                "fonts": [{"rel_path": "../outside_escape.txt", "sha256": "a" * 64}],
                "audio": [{"rel_path": "audio/bgm/room_tone_cc0.wav", "sha256": ""}],
            }
            (Path(td) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            status = verify_cache_integrity(td)
            self.assertFalse(status.fonts_ok)
            self.assertFalse(status.audio_ok)
            self.assertTrue(any("escapes cache_dir" in m for m in status.checksum_mismatches))
            self.assertTrue(any("missing sha256" in m for m in status.checksum_mismatches))

    def test_doctor_report_structure_and_edge_tts_notice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = run_hardware_probe(cache_dir=td, run_smoke_encode=False)
            text = format_doctor_report(report)
            self.assertIn("Edge-TTS", text)
            self.assertIn("DEV-ONLY", text)
            self.assertIn("HardwareProbe v2", text)


@unittest.skipUnless(HAS_PYDANTIC, "Pydantic v2 not installed in this Python runtime")
class TestM0PydanticSchemas(unittest.TestCase):
    def test_subtitle_style_contract_and_fuzz_guards(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.subtitle_style import AIBadgeConfig, SubtitleStyleConfig, load_subtitle_style

        cfg = load_subtitle_style()
        self.assertEqual(cfg.font_family, "Noto Sans CJK SC")
        self.assertEqual(cfg.max_chars_per_line, 16)
        self.assertGreater(cfg.bottom_safe_zone_height_px(2), cfg.bottom_safe_zone_height_px(1))
        box = cfg.ai_badge_box_px()
        self.assertGreater(box["x"], 1500)

        with self.assertRaises(ValidationError):
            SubtitleStyleConfig(outline_px=float("inf"))
        with self.assertRaises(ValidationError):
            SubtitleStyleConfig(
                canvas_width=200,
                ai_badge=AIBadgeConfig(width_px=180, margin_right_px=50),
            )

    def test_common_schema_fuzz_guards_and_style_profile(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.common import JobState, StyleProfileConfig, merge_style_config

        cfg, warns = merge_style_config(
            profile_overrides={"estimated_visual_change_s": 2.2, "target_chars_per_sec": 5.0},
            cli_overrides={"target_chars_per_sec": 4.6, "effective_visual_change_s": 9.0},
        )
        self.assertEqual(cfg.target_chars_per_sec, 4.6)
        self.assertEqual(cfg.effective_visual_change_s, 3.5)
        self.assertTrue(cfg.rhythm_clamped_to_floor)
        self.assertTrue(any("RHYTHM_CLAMPED_TO_FLOOR" in w for w in warns))
        self.assertTrue(any("DERIVED_FIELD_IGNORED" in w for w in warns))

        with self.assertRaises(ValidationError):
            StyleProfileConfig(effective_visual_change_s=float("nan"))
        with self.assertRaises(ValidationError):
            JobState(job_id="job..1", title="bad")
        with self.assertRaises(ValidationError):
            JobState(job_id="job.", title="bad")
        with self.assertRaises(ValidationError):
            JobState(job_id="j1", title="bad", max_cost_usd=float("inf"))
        with self.assertRaises(ValidationError):
            JobState(job_id="j1", title="bad", script_source_sha256="not_a_sha")

    def test_script_schema_invariants(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.script import (
            CompiledBeatSchema,
            CompiledChapterScriptSchema,
            ScriptCompiledArtifact,
            TextSpanSchema,
        )

        with self.assertRaises(ValidationError):
            TextSpanSchema(
                span_id="s1",
                beat_id="b01",
                display_text="abc",
                spoken_text="abc",
                rule="plain",
                display_start=0,
                display_end=2,
                spoken_start=0,
                spoken_end=3,
            )

        valid_span = TextSpanSchema(
            span_id="s1",
            beat_id="b01",
            display_text="你好",
            spoken_text="你好",
            rule="plain",
            display_start=0,
            display_end=2,
            spoken_start=0,
            spoken_end=2,
        )
        beat = CompiledBeatSchema(
            chapter_id="ch01",
            beat_id="b01",
            raw_text="你好",
            display="你好",
            spoken="你好",
            est_dur_ms=1000,
            spans=[valid_span],
        )
        with self.assertRaises(ValidationError):
            CompiledChapterScriptSchema(
                chapter_id="ch01", audio_hash="a" * 64, est_total_dur_ms=999, beats=[beat]
            )
        ch = CompiledChapterScriptSchema(
            chapter_id="ch01", audio_hash="a" * 64, est_total_dur_ms=1000, beats=[beat]
        )
        with self.assertRaises(ValidationError):
            ScriptCompiledArtifact(job_id="j1", source_sha256="a" * 64, chapters=[ch, ch])

    def test_storyboard_hard_budgets_control_chars_and_license_gate(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.common import AssetLicenseType, AssetManifest, AssetManifestEntry
        from backend.schemas.storyboard import DataChartPayload, EditorialCardPayload

        card = EditorialCardPayload(title="安史之乱影响", bullets=["人口骤降", "藩镇割据形成"])
        self.assertEqual(card.title, "安史之乱影响")

        with self.assertRaises(ValidationError):
            EditorialCardPayload(title="这是一个超过十四个字的非法标题测试", bullets=["ok"])
        with self.assertRaises(ValidationError):
            EditorialCardPayload(title="   ", bullets=["ok"])
        with self.assertRaises(ValidationError):
            EditorialCardPayload(title="标题\n换行", bullets=["ok"])
        with self.assertRaises(ValidationError):
            DataChartPayload(
                title="增速",
                source_quotes=["2020年为1"],
                points=[{"label": "2020", "value": float("nan")}, {"label": "2025", "value": 2.0}],
            )

        manifest = AssetManifest(
            job_id="j1",
            assets=[AssetManifestEntry(asset_id="img1", kind="image", path="assets/a.png", license=AssetLicenseType.UNKNOWN)],
        )
        self.assertEqual(len(manifest.validate_for_export(prod=False)), 1)
        with self.assertRaises(ValueError):
            manifest.validate_for_export(prod=True)

    def test_timeline_invariants_breathing_tail_and_subtitles(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.timeline import (
            BeatTimelineSlotSchema,
            ChapterTimelineSchema,
            SmartSubCueSchema,
            TimelineCompiledArtifact,
        )

        ch = ChapterTimelineSchema(
            chapter_id="ch01",
            fps=30,
            chapter_audio_dur_ms=1000,
            chapter_slot_dur_ms=1400,
            breathing_tail_ms=400,
            breathing_tail_frames=12,
            lcs_match_ratio=0.99,
            interpolated_ratio=0.01,
            beats=[
                BeatTimelineSlotSchema(
                    beat_id="b01",
                    min_start_ms=0,
                    max_end_ms=450,
                    slot_start_ms=0,
                    slot_end_ms=500,
                    slot_dur_ms=500,
                    start_frame=0,
                    end_frame=15,
                    frame_count=15,
                ),
                BeatTimelineSlotSchema(
                    beat_id="b02",
                    min_start_ms=500,
                    max_end_ms=1000,
                    slot_start_ms=500,
                    slot_end_ms=1400,
                    slot_dur_ms=900,
                    start_frame=15,
                    end_frame=42,
                    frame_count=27,
                    breathing_tail_ms=400,
                    breathing_tail_frames=12,
                ),
            ],
            subtitles=[
                SmartSubCueSchema(cue_index=1, beat_id="b01", start_ms=0, end_ms=450, lines=["第一句"])
            ],
        )
        self.assertEqual(sum(b.frame_count for b in ch.beats), 42)
        art = TimelineCompiledArtifact(job_id="j1", fps=30, chapters=[ch])
        self.assertEqual(len(art.chapters), 1)

        with self.assertRaises(ValidationError):
            TimelineCompiledArtifact(job_id="j1", fps=30, chapters=[ch, ch])
        with self.assertRaises(ValidationError):
            TimelineCompiledArtifact(job_id="j1", fps=60, chapters=[ch])
        with self.assertRaises(ValidationError):
            ChapterTimelineSchema(
                chapter_id="ch01",
                fps=30,
                chapter_audio_dur_ms=1000,
                chapter_slot_dur_ms=1400,
                breathing_tail_ms=400,
                breathing_tail_frames=12,
                lcs_match_ratio=1.0,
                interpolated_ratio=0.0,
                beats=[
                    BeatTimelineSlotSchema(
                        beat_id="b01",
                        min_start_ms=0,
                        max_end_ms=450,
                        slot_start_ms=0,
                        slot_end_ms=500,
                        slot_dur_ms=500,
                        start_frame=0,
                        end_frame=15,
                        frame_count=15,
                        breathing_tail_ms=100,
                        breathing_tail_frames=3,
                    ),
                    BeatTimelineSlotSchema(
                        beat_id="b02",
                        min_start_ms=500,
                        max_end_ms=1000,
                        slot_start_ms=500,
                        slot_end_ms=1400,
                        slot_dur_ms=900,
                        start_frame=15,
                        end_frame=42,
                        frame_count=27,
                        breathing_tail_ms=400,
                        breathing_tail_frames=12,
                    ),
                ],
            )
        with self.assertRaises(ValidationError):
            ChapterTimelineSchema(
                chapter_id="ch01",
                fps=30,
                chapter_audio_dur_ms=1000,
                chapter_slot_dur_ms=1000,
                lcs_match_ratio=1.0,
                interpolated_ratio=0.0,
                beats=[
                    BeatTimelineSlotSchema(
                        beat_id="b01",
                        min_start_ms=0,
                        max_end_ms=1000,
                        slot_start_ms=0,
                        slot_end_ms=1000,
                        slot_dur_ms=1000,
                        start_frame=0,
                        end_frame=30,
                        frame_count=30,
                    )
                ],
                subtitles=[
                    SmartSubCueSchema(cue_index=1, beat_id="b99", start_ms=0, end_ms=500, lines=["孤立字幕"])
                ],
            )


if __name__ == "__main__":
    unittest.main()
