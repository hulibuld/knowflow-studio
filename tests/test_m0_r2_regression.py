"""Milestone 0 Round-2 & external-review adversarial regression tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from importlib import resources
from pathlib import Path

from backend.core.hardware import verify_cache_integrity
from backend.core.lock import JobLock
from backend.core.security import Scrubber
from backend.core.telemetry import CostGuard
from backend.providers.llm.openai_compat import (
    ModelPricing,
    OpenAICompatClient,
    estimate_chat_cost_usd,
)

try:
    import pydantic  # noqa: F401

    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False


class TestM0Round2StdlibRegression(unittest.TestCase):
    def test_r2_security_json_digest_set_cycle_and_hyphen_keys(self) -> None:
        scrubber = Scrubber()
        raw = (
            '{"Authorization": "Bearer   tok_1", "api_key": "k_xyz"}\n'
            'Authorization: Digest username="admin", response="deadbeef123456"\n'
            "prefix_sk-proj-ABCDEFGHIJKLMN1234_suffix\n"
            '"C:\\\\Users\\\\bob"\n'
        )
        out = scrubber.scrub_text(raw)
        for leaked in ("tok_1", "k_xyz", "deadbeef123456", "ABCDEFGHIJKLMN1234", "bob"):
            self.assertNotIn(leaked, out, f"Leaked {leaked!r} in:\n{out}")

        s_out = scrubber.scrub_obj({"/home/alice/secret.txt", "sk-proj-ABCDEFGHIJKLMN1234"})
        self.assertIsInstance(s_out, set)
        for item in s_out:
            self.assertNotIn("alice", item)
            self.assertNotIn("ABCDEFGHIJKLMN1234", item)

        cyc: dict = {"API-KEY": "leak_1", "Set-Cookie": "leak_2"}
        cyc["self"] = cyc
        c_out = scrubber.scrub_obj(cyc)
        self.assertEqual(c_out["API-KEY"], "[REDACTED_SECRET]")
        self.assertEqual(c_out["Set-Cookie"], "[REDACTED_SECRET]")
        self.assertEqual(c_out["self"], "[CIRCULAR_REF]")

    def test_r2_hardware_malformed_manifest_and_directory_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "manifest.json").write_text("[1, 2, 3]", encoding="utf-8")
            res1 = verify_cache_integrity(td)
            self.assertFalse(res1.fonts_ok)

            subdir = Path(td) / "fonts" / "subdir"
            subdir.mkdir(parents=True, exist_ok=True)
            (Path(td) / "manifest.json").write_text(
                json.dumps({"fonts": [{"rel_path": "fonts/subdir", "sha256": "a" * 64}], "audio": ["bad"]}),
                encoding="utf-8",
            )
            res2 = verify_cache_integrity(td)
            self.assertFalse(res2.fonts_ok)
            self.assertFalse(res2.audio_ok)

    def test_r2_cost_guard_bool_lock_timeout_and_llm_client_guards(self) -> None:
        with self.assertRaises(TypeError):
            CostGuard(max_cost_usd=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            JobLock("/tmp/kf_bad_timeout.lock", timeout=-1.0)
        with self.assertRaises(ValueError):
            OpenAICompatClient(api_key="k", base_url="http" + "://127.0.0.1:9999/v1", timeout_s=0)
        with self.assertRaises(ValueError):
            OpenAICompatClient(api_key="k", base_url="http" + "://127.0.0.1:9999/v1?api_key=x")

        neg_client = OpenAICompatClient(
            api_key="k",
            base_url="http" + "://127.0.0.1:9999/v1",
            transport=lambda req, t: (
                200,
                b'{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":-100,"completion_tokens":10}}',
            ),
        )
        with self.assertRaises(RuntimeError):
            neg_client.chat_completion([{"role": "user", "content": "hi"}])

        trunc_body = ("x" * 395 + "sk-proj-ABCDEFGHIJKLMN1234").encode("utf-8")
        err_client = OpenAICompatClient(
            api_key="k",
            base_url="http" + "://127.0.0.1:9999/v1",
            max_retries=0,
            transport=lambda req, t: (400, trunc_body),
        )
        with self.assertRaises(RuntimeError) as ctx:
            err_client.chat_completion([{"role": "user", "content": "hi"}])
        self.assertNotIn("sk-pr", str(ctx.exception))

    def test_r3_ollama_local_empty_api_key_list_jobs_and_setup_exit_code(self) -> None:
        from backend.cli.main import main as cli_main
        from backend.cli.setup import FONT_SPECS, run_setup
        from backend.core.storage import atomic_write_json, list_jobs

        # 1. Local Ollama (127.0.0.1) works with empty api_key & omits Authorization header
        seen_headers: dict = {}

        def ollama_transport(req, timeout_s):
            seen_headers.update({k.lower(): v for k, v in req.header_items()})
            return 200, b'{"choices":[{"message":{"content":"ollama_ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":3}}'

        ollama_client = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            model="qwen2.5:14b",
            transport=ollama_transport,
        )
        res = ollama_client.chat_completion([{"role": "user", "content": "hi"}])
        self.assertEqual(res.content, "ollama_ok")
        self.assertNotIn("authorization", seen_headers)

        # 2. list_jobs direct scan of jobs/*/job.json (sorted by updated_at desc, corrupt resilient)
        with tempfile.TemporaryDirectory() as td:
            atomic_write_json(Path(td) / "j_old" / "job.json", {"job_id": "j_old", "updated_at": "2026-01-01T00:00:00Z"})
            atomic_write_json(Path(td) / "j_new" / "job.json", {"job_id": "j_new", "updated_at": "2026-12-31T12:00:00Z"})
            (Path(td) / "j_bad").mkdir()
            (Path(td) / "j_bad" / "job.json").write_text("{corrupt json", encoding="utf-8")
            (Path(td) / "not_a_dir.txt").write_text("ignore", encoding="utf-8")

            jobs = list_jobs(td)
            self.assertEqual([j["job_id"] for j in jobs], ["j_new", "j_old"])
            jobs_with_corrupt = list_jobs(td, include_corrupt=True)
            self.assertEqual(len(jobs_with_corrupt), 3)
            self.assertTrue(any(j.get("_corrupt") for j in jobs_with_corrupt))

        # 3. FONT_SPECS have pinned official URLs & 64-hex SHA-256 digests
        for spec in FONT_SPECS:
            self.assertTrue(spec.default_url and spec.default_url.startswith("https://"))
            self.assertIsNotNone(spec.expected_sha256)
            self.assertEqual(len(spec.expected_sha256 or ""), 64)

        # 4. setup splits command_ok vs cache_ready, marks starter_placeholder, returns exit code 1 on failure
        with tempfile.TemporaryDirectory() as td:
            ok_res = run_setup(cache_dir=td, skip_render=True, skip_fonts=True, skip_audio=False)
            self.assertTrue(ok_res["command_ok"])
            self.assertTrue(ok_res["ok"])
            self.assertFalse(ok_res["cache_ready"])
            self.assertTrue(ok_res["partial_check"])
            self.assertEqual(ok_res["skipped_steps"], ["render", "fonts"])

            manifest = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
            audio_by_id = {a["asset_id"]: a for a in manifest["audio"]}
            self.assertFalse(audio_by_id["cc0_room_tone_minus55dbfs"]["starter_placeholder"])
            self.assertTrue(audio_by_id["cc0_ambient_pad_bgm"]["starter_placeholder"])
            self.assertTrue(audio_by_id["cc0_soft_tick_sfx"]["starter_placeholder"])

            empty_fonts = Path(td) / "empty_fonts"
            empty_fonts.mkdir()
            rc = cli_main(
                [
                    "setup",
                    "--cache-dir",
                    td,
                    "--font-source-dir",
                    str(empty_fonts),
                    "--skip-render",
                    "--skip-audio",
                ]
            )
            self.assertEqual(rc, 1)

    def test_r4_cjk_token_estimate_retry_after_scrubber_precision_and_packaged_assets(self) -> None:
        # 1. Conservative CJK input token estimation (~1.2 tokens/char)
        pricing = ModelPricing(input_per_1m_usd=1.0, output_per_1m_usd=0.0)
        est = estimate_chat_cost_usd(
            [{"role": "user", "content": "汉" * 1000}],
            max_output_tokens=1,
            pricing=pricing,
        )
        self.assertAlmostEqual(est, 1200 / 1_000_000.0, places=9)

        # 2. HTTP 429 honors Retry-After header; fallback backoff scales beyond 2s
        slept: list[float] = []
        attempt_box = {"n": 0}

        def retry_transport(req, timeout_s):
            attempt_box["n"] += 1
            if attempt_box["n"] == 1:
                return 429, {"Retry-After": "7"}, b'{"error":"rate_limit"}'
            if attempt_box["n"] == 2:
                return 429, {}, b'{"error":"rate_limit"}'
            return 200, {}, b'{"choices":[{"message":{"content":"recovered"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}'

        client = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            max_retries=2,
            backoff_base_s=4.0,
            max_backoff_s=16.0,
            transport=retry_transport,
            sleep_fn=slept.append,
        )
        out = client.chat_completion([{"role": "user", "content": "hi"}])
        self.assertEqual(out.content, "recovered")
        self.assertEqual(len(slept), 2)
        self.assertAlmostEqual(slept[0], 7.0, places=3)
        self.assertGreaterEqual(slept[1], 6.5)  # 4.0 * 2**1 = 8.0 with jitter

        # 3. Scrubber does not mangle normal log fields & ignores short registered secrets (<6 chars)
        scrubber = Scrubber(secrets=["ok", "a", "real_secret_token_99"])
        log_line = "beat key=ch01_b01 token=的 status=ok real_secret_token_99 token=long_ascii_secret_value_1234"
        cleaned = scrubber.scrub_text(log_line)
        self.assertIn("key=ch01_b01", cleaned)
        self.assertIn("token=的", cleaned)
        self.assertIn("status=ok", cleaned)
        self.assertNotIn("real_secret_token_99", cleaned)
        self.assertNotIn("long_ascii_secret_value_1234", cleaned)

        # 4. Packaged read-only assets accessible via importlib.resources
        sub_txt = resources.files("backend.assets").joinpath("subtitle_style.json").read_text(encoding="utf-8")
        poly_txt = resources.files("backend.assets").joinpath("polyphones.yaml").read_text(encoding="utf-8")
        self.assertIn("Noto Sans CJK SC", sub_txt)
        self.assertIn("大宛", poly_txt)


@unittest.skipUnless(HAS_PYDANTIC, "Pydantic v2 not installed in this Python runtime")
class TestM0Round2PydanticRegression(unittest.TestCase):
    def test_r2_common_script_timeline_and_subtitle_style_invariants(self) -> None:
        from pydantic import ValidationError
        from backend.schemas.common import AssetManifestEntry, merge_style_config
        from backend.schemas.script import CompiledBeatSchema, TextSpanSchema
        from backend.schemas.subtitle_style import AIBadgeConfig, SubtitleStyleConfig

        with self.assertRaises(ValueError):
            merge_style_config(cli_overrides={"estimated_visual_change_s": True})
        with self.assertRaises(ValidationError):
            AssetManifestEntry(asset_id="../../etc/passwd", kind="font", path="../../etc/passwd")
        with self.assertRaises(ValidationError):
            AssetManifestEntry(asset_id="font_ok", kind="font", path="../escape.ttf")

        # Non-contiguous span offsets rejected
        with self.assertRaises(ValidationError):
            CompiledBeatSchema(
                chapter_id="ch01",
                beat_id="b01",
                raw_text="你好世界",
                display="你好世界",
                spoken="你好世界",
                est_dur_ms=1000,
                spans=[
                    TextSpanSchema(
                        span_id="s1",
                        beat_id="b01",
                        display_text="你好",
                        spoken_text="你好",
                        rule="plain",
                        display_start=10,
                        display_end=12,
                        spoken_start=0,
                        spoken_end=2,
                    ),
                    TextSpanSchema(
                        span_id="s2",
                        beat_id="b01",
                        display_text="世界",
                        spoken_text="世界",
                        rule="plain",
                        display_start=2,
                        display_end=4,
                        spoken_start=2,
                        spoken_end=4,
                    ),
                ],
            )

        # Tiny canvas where safe zone >= canvas_height rejected
        with self.assertRaises(ValidationError):
            SubtitleStyleConfig(
                canvas_width=400,
                canvas_height=120,
                margin_horizontal_px=50,
                ai_badge=AIBadgeConfig(width_px=80, height_px=20, margin_top_px=5, margin_right_px=5),
            )


if __name__ == "__main__":
    unittest.main()
