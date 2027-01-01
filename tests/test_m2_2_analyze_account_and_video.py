"""Unit & contract tests for M2-2 (`analyze-account` & `analyze-video`)."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

from backend.cli.main import main as cli_main
from backend.core.telemetry import CostBudgetExceededError, CostGuard, TelemetryRecorder
from backend.providers.asr.base import AsrError
from backend.providers.asr.transcribe import OpenAICompatAsrProvider
from backend.ref.analyze_account import (
    MAX_ACCOUNT_TRANSCRIPTS,
    RefAnalysisError,
    analyze_account_transcripts,
    parse_transcript_text,
)
from backend.ref.analyze_video import (
    analyze_video_file,
    format_srt_timestamp,
)
from backend.ref.manifest import load_import_manifest, scan_and_update_manifest
from backend.stages.s2_script_compiler import load_style_profile, resolve_script_style_config


def _write_wav(path: Path, duration_s: float = 2.0, sr: int = 16000) -> None:
    n_frames = int(sr * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_frames)


def _write_test_mp4_with_audio(path: Path, duration_s: float = 2.0) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x90:r=10:d={duration_s}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=16000:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0 and path.is_file() and path.stat().st_size > 0


class TestM22AnalyzeAccountAndVideo(unittest.TestCase):
    def test_01_analyze_account_multi_format_and_stage2_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "对标账号文稿库"
            corpus.mkdir()

            (corpus / "01_econ.md").write_text(
                "---\ntitle: 货币超发真相\n---\n# 为什么物价没按你想的涨？\n\n"
                "你以为印钞机一开物价就必然暴涨吗？其实根据2024年国家统计局数据，CPI仅上涨0.2%。\n\n"
                "但是货币流通速度下降了35%。换句话说，钱留在金融体系里没有进入消费端。因此理解货币乘数才是关键。\n",
                encoding="utf-8",
            )
            (corpus / "02_hist.txt").write_text(
                "为什么罗马帝国在公元3世纪突然通胀飙升？数据显示银币含银量从95%暴跌到2%。\n\n"
                "然而很多人以为只是战争耗尽了国库。更重要的是，税收体系彻底失去了信用基础。所以帝国财政最终崩盘。\n",
                encoding="utf-8",
            )
            (corpus / "03_soc.srt").write_text(
                "1\n00:00:00,000 --> 00:00:04,500\n你以为通勤时间长只是因为路堵吗？\n\n"
                "2\n00:00:04,500 --> 00:00:09,000\n研究表明超过60%的拥堵来自职住分离。\n\n"
                "3\n00:00:09,000 --> 00:00:14,000\n但是城市规划往往只修路不改分区。\n",
                encoding="utf-8",
            )
            (corpus / "04_bio.vtt").write_text(
                "WEBVTT\n\n00:00.000 --> 00:04.000\n<b>为什么深海鱼不会在1000米水压下被压扁？</b>\n\n"
                "00:04.500 --> 00:09.000\nNature论文指出它们体内富含氧化三甲胺，不过一旦捞上岸反而会失活。\n",
                encoding="utf-8",
            )
            # Empty file should be skipped with a warning
            (corpus / "05_empty.txt").write_text("   \n\n", encoding="utf-8")

            prof_dir = root / "out_profile"
            res = analyze_account_transcripts(corpus, output_dir=prof_dir, profile_name="泛科普对标")
            self.assertTrue(res.output_path.is_file())
            self.assertEqual(res.transcript_count, 4)
            self.assertEqual(res.skipped_count, 1)
            self.assertEqual(res.writing_style["hook_style"], "contrarian_question")
            self.assertGreater(res.writing_style["data_citation_density_per_1000_chars"], 5.0)
            self.assertGreaterEqual(res.writing_style["max_beat_chars"], 48)
            self.assertLessEqual(res.writing_style["max_beat_chars"], 160)
            self.assertNotIn("effective_visual_change_s", res.writing_style)

            # Seamless Stage-2 `--style-profile` load with ZERO DERIVED_FIELD_IGNORED warnings
            loaded = load_style_profile(prof_dir)
            self.assertEqual(loaded["hook_style"], "contrarian_question")
            resolved = resolve_script_style_config(profile_dir=prof_dir)
            self.assertEqual(resolved.hook_style, "contrarian_question")
            self.assertEqual(resolved.max_beat_chars, res.writing_style["max_beat_chars"])
            self.assertEqual(resolved.target_chars_per_sec, res.writing_style["target_chars_per_sec"])
            self.assertFalse(any("DERIVED_FIELD_IGNORED" in w for w in resolved.warnings))

    def test_02_analyze_account_cap_50_symlinks_and_llm_refinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            many_dir = root / "many"
            many_dir.mkdir()
            for i in range(55):
                (many_dir / f"doc_{i:02d}.txt").write_text(
                    f"第{i}篇测试文稿：2024年全球装机增长30%，但是电网消纳仍是瓶颈。",
                    encoding="utf-8",
                )

            res = analyze_account_transcripts(many_dir, output_dir=root / "p50")
            self.assertEqual(res.transcript_count, MAX_ACCOUNT_TRANSCRIPTS)
            self.assertTrue(any("REF_TRANSCRIPT_CAP_APPLIED" in w for w in res.warnings))

            # Optional LLM refinement + telemetry
            class _FakeLLM:
                def chat_json(self, messages, *, operation="", cost_guard=None, telemetry=None):
                    return SimpleNamespace(
                        parsed_json={
                            "hook_style": "data_shock",
                            "tone_summary": "冷静克制、数据驱动的泛科普叙事",
                            "rhetorical_patterns": ["先抛反差数据", "因果链层层递进"],
                        },
                        cost_usd=0.0042,
                    )

            tel = TelemetryRecorder(job_id="m22_acc")
            res_llm = analyze_account_transcripts(
                many_dir,
                output_dir=root / "p_llm",
                max_transcripts=5,
                llm_client=_FakeLLM(),
                telemetry=tel,
            )
            self.assertEqual(res_llm.transcript_count, 5)
            self.assertEqual(res_llm.writing_style["analysis_mode"], "deterministic_plus_llm")
            self.assertEqual(res_llm.writing_style["hook_style"], "data_shock")
            self.assertAlmostEqual(res_llm.cost_usd, 0.0042, places=6)

            # Empty directory -> REF_NO_TRANSCRIPTS
            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaises(RefAnalysisError) as cm_empty:
                analyze_account_transcripts(empty_dir)
            self.assertEqual(cm_empty.exception.code, "REF_NO_TRANSCRIPTS")

            # Symlink inside directory -> REF_SYMLINK_FORBIDDEN
            sym_dir = root / "sym"
            sym_dir.mkdir()
            target = root / "outside.txt"
            target.write_text("outside", encoding="utf-8")
            (sym_dir / "leak.txt").symlink_to(target)
            with self.assertRaises(RefAnalysisError) as cm_sym:
                analyze_account_transcripts(sym_dir)
            self.assertEqual(cm_sym.exception.code, "REF_SYMLINK_FORBIDDEN")

            # Invalid max_transcripts
            for bad_max in (0, 51, -1, True):
                with self.assertRaises(RefAnalysisError) as cm_bad:
                    analyze_account_transcripts(many_dir, max_transcripts=bad_max)  # type: ignore[arg-type]
                self.assertEqual(cm_bad.exception.code, "REF_INVALID_ARGUMENT")

    def test_03_analyze_video_mp4_audio_extract_asr_breakdown_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "sample_explainer.mp4"
            has_mp4 = _write_test_mp4_with_audio(mp4, duration_s=2.0)
            media = mp4 if has_mp4 else (root / "sample_explainer.wav")
            if not has_mp4:
                _write_wav(media, duration_s=2.0)

            # Scan manifest first so analyze_video can auto-match and update checkpoint
            scan_res = scan_and_update_manifest(root)
            self.assertEqual(len(scan_res.manifest.items), 1)
            item_id = scan_res.manifest.items[0].item_id

            asr_payload = {
                "text": "为什么全球航运80%都绕不开这几条海峡？但是很少人注意到保险费率的变化。因此一旦海峡受阻，全球通胀都会迅速抬头。",
                "language": "zh",
                "duration": 42.0,
                "segments": [
                    {"start": 0.0, "end": 6.5, "text": "为什么全球航运80%都绕不开这几条海峡？"},
                    {"start": 7.2, "end": 18.0, "text": "根据2024年联合国贸发会议报告，苏伊士运河承担了12%的贸易量。"},
                    {"start": 19.6, "end": 31.5, "text": "但是很少人注意到保险费率的变化，绕行好望角会让单次航程增加10天。"},
                    {"start": 32.5, "end": 42.0, "text": "因此一旦海峡受阻，全球通胀都会迅速抬头。"},
                ],
            }

            def _mock_transport(req, timeout_s):
                return 200, {}, json.dumps(asr_payload, ensure_ascii=False).encode("utf-8")

            provider = OpenAICompatAsrProvider(
                api_key="sk-test-1234567890",
                base_url="https://api.openai.com/v1",
                transport=_mock_transport,
            )
            tel = TelemetryRecorder(job_id="m22_vid")
            res = analyze_video_file(
                media,
                output_dir=root / "video_out",
                asr_provider=provider,
                language="zh",
                max_cost_usd=1.0,
                telemetry=tel,
                keep_audio=has_mp4,
                manifest_path=scan_res.manifest_path,
            )

            self.assertTrue(res.transcript_json_path.is_file())
            self.assertTrue(res.transcript_srt_path.is_file())
            self.assertTrue(res.analysis_json_path.is_file())
            self.assertTrue(res.manifest_updated)
            if has_mp4:
                self.assertIsNotNone(res.extracted_audio_path)
                self.assertTrue(res.extracted_audio_path.is_file())  # type: ignore[union-attr]

            srt_content = res.transcript_srt_path.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:06,500", srt_content)
            self.assertIn("00:00:32,500 --> 00:00:42,000", srt_content)

            analysis = json.loads(res.analysis_json_path.read_text(encoding="utf-8"))
            self.assertEqual(analysis["opening_hook"]["hook_style"], "contrarian_question")
            self.assertEqual(analysis["duration_ms"], 42_000)
            self.assertGreaterEqual(len(analysis["sections"]), 3)
            self.assertEqual(analysis["sections"][0]["role"], "hook")
            self.assertEqual(analysis["sections"][-1]["role"], "outro")
            self.assertGreaterEqual(analysis["pause_stats"]["pause_count_ge_500ms"], 3)

            # Verify manifest checkpoint updated cleanly
            updated_manifest = load_import_manifest(scan_res.manifest_path)
            it = next(x for x in updated_manifest.items if x.item_id == item_id)
            self.assertEqual(it.status, "analyzed")
            self.assertEqual(it.duration_ms, 42_000)
            self.assertEqual(it.transcript_path, "video_out/transcript.json")
            self.assertEqual(it.analysis_path, "video_out/video_analysis.json")

    def test_04_analyze_video_guards_budget_prod_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "clip.wav"
            _write_wav(wav, duration_s=10.0)

            # 1. --prod forbids dev_stub
            with self.assertRaises(AsrError) as cm_prod:
                analyze_video_file(wav, output_dir=root / "o1", asr_backend="dev_stub", prod=True)
            self.assertEqual(cm_prod.exception.code, "DEV_ASR_FORBIDDEN_IN_PROD")

            # 2. --max-cost-usd blocks over-budget ASR call before transport
            called = {"n": 0}

            def _should_not_run(req, timeout_s):
                called["n"] += 1
                return 200, {}, b'{"text":"x","duration":10.0}'

            prov = OpenAICompatAsrProvider(
                api_key="sk-test-1234567890",
                usd_per_min=0.06,
                transport=_should_not_run,
            )
            with self.assertRaises(CostBudgetExceededError):
                analyze_video_file(wav, output_dir=root / "o2", asr_provider=prov, max_cost_usd=0.001)
            self.assertEqual(called["n"], 0)

            # 3. Unsupported extension rejected
            bad = root / "notes.pdf"
            bad.write_bytes(b"%PDF-1.4")
            with self.assertRaises(RefAnalysisError) as cm_ext:
                analyze_video_file(bad, output_dir=root / "o3", asr_backend="dev_stub")
            self.assertEqual(cm_ext.exception.code, "REF_UNSUPPORTED_MEDIA")

            # 4. CLI end-to-end: analyze-account --json and analyze-video --json
            tdir = root / "cli_transcripts"
            tdir.mkdir()
            (tdir / "ep1.md").write_text("为什么芯片越来越贵？据统计2024年3nm晶圆价格突破2万美元。", encoding="utf-8")

            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = cli_main(["ref", "analyze-account", str(tdir), "--output-dir", str(root / "cli_prof"), "--json"])
            self.assertEqual(rc1, 0)
            out1 = json.loads(buf1.getvalue())
            self.assertTrue(out1["ok"])
            self.assertEqual(out1["transcript_count"], 1)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main(
                    ["ref", "analyze-video", str(wav), "--output-dir", str(root / "cli_vid"), "--asr-backend", "dev_stub", "--json"]
                )
            self.assertEqual(rc2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertTrue(out2["ok"])
            self.assertEqual(out2["asr_provider"], "dev_stub")
            self.assertGreaterEqual(out2["section_count"], 1)

            # CLI error path returns exit code 1 + structured JSON
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = cli_main(
                    ["ref", "analyze-video", str(wav), "--asr-backend", "dev_stub", "--prod", "--json"]
                )
            self.assertEqual(rc3, 1)
            out3 = json.loads(buf3.getvalue())
            self.assertFalse(out3["ok"])
            self.assertEqual(out3["error_code"], "DEV_ASR_FORBIDDEN_IN_PROD")

    def test_05_srt_timestamp_and_transcript_parsers(self) -> None:
        self.assertEqual(format_srt_timestamp(0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(3_661_045), "01:01:01,045")
        self.assertEqual(format_srt_timestamp(-50), "00:00:00,000")
        parsed_vtt = parse_transcript_text(
            "WEBVTT\nKind: captions\n\n00:01.000 --> 00:03.500\n<c>你好</c>世界\n",
            suffix=".vtt",
        )
        self.assertIn("你好世界", parsed_vtt)



    def test_06_round1_adversarial_hardening_regression(self) -> None:
        from backend.providers.asr.transcribe import TranscriptResult, TranscriptSegment
        from backend.ref.analyze_video import build_video_structural_breakdown, render_transcript_srt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. [P0] keep_audio=True rejects pre-existing symlink at dest_audio
            mp4 = root / "clip.mp4"
            if _write_test_mp4_with_audio(mp4, duration_s=1.0):
                out_dir = root / "out_sym"
                out_dir.mkdir()
                victim = root / "victim.txt"
                victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
                (out_dir / "clip_extracted.wav").symlink_to(victim)
                with self.assertRaises(RefAnalysisError) as cm_sym:
                    analyze_video_file(mp4, output_dir=out_dir, asr_backend="dev_stub", keep_audio=True)
                self.assertEqual(cm_sym.exception.code, "REF_SYMLINK_FORBIDDEN")
                self.assertEqual(victim.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE")

            # 2. [P1] llm_client returning NaN / inf / negative / bool cost_usd rejected
            tdir = root / "tdir"
            tdir.mkdir()
            (tdir / "a.txt").write_text("为什么通胀会出现？据2024年统计数据增长5%。", encoding="utf-8")
            for bad_cost in (float("nan"), float("inf"), -1.0, True):
                class _BadLLM:
                    def __init__(self, c):
                        self._c = c
                    def chat_json(self, *a, **kw):
                        return SimpleNamespace(parsed_json={"hook_style": "data_shock"}, cost_usd=self._c)
                with self.assertRaises(RefAnalysisError) as cm_c:
                    analyze_account_transcripts(tdir, output_dir=root / "o_llm", llm_client=_BadLLM(bad_cost))
                self.assertEqual(cm_c.exception.code, "REF_LLM_ANALYSIS_FAILED")

            # 3. [P2] VTT multi-line STYLE/NOTE/Kind blocks stripped, SRT numeric spoken text preserved
            vtt = (
                "WEBVTT\nKind: captions\nLanguage: zh\n\n"
                "STYLE\n::cue { color: yellow; }\n\n"
                "NOTE\ncomment line 2\n\n"
                "00:00.000 --> 00:02.000\n真正正文\n"
            )
            parsed_vtt = parse_transcript_text(vtt, suffix=".vtt")
            self.assertEqual(parsed_vtt, "真正正文")
            srt = "1\n00:00:00,000 --> 00:00:02,000\n2025\n\n2\n00:00:02,000 --> 00:00:04,000\n你好\n"
            self.assertEqual(parse_transcript_text(srt, suffix=".srt"), "2025\n你好")

            # 4. [P2] output_path existing dir & both output_path+output_dir rejected
            existing_dir = root / "existing_dir"
            existing_dir.mkdir()
            with self.assertRaises(RefAnalysisError) as cm_dir:
                analyze_account_transcripts(tdir, output_path=existing_dir)
            self.assertEqual(cm_dir.exception.code, "REF_INVALID_OUTPUT_PATH")
            with self.assertRaises(RefAnalysisError) as cm_both:
                analyze_account_transcripts(tdir, output_path=root / "a.yaml", output_dir=root / "b")
            self.assertEqual(cm_both.exception.code, "REF_INVALID_ARGUMENT")

            # 5. [P2] format_srt_timestamp rejects bool; render_transcript_srt contiguous numbering;
            # out-of-order segments & duration_ms=0 handled cleanly
            with self.assertRaises(TypeError):
                format_srt_timestamp(True)  # type: ignore[arg-type]
            srt_out = render_transcript_srt([
                TranscriptSegment(0, 1000, "第一句"),
                TranscriptSegment(1000, 2000, "   \t "),
                TranscriptSegment(2000, 3000, "第三句"),
            ])
            self.assertIn("1\n00:00:00,000 --> 00:00:01,000\n第一句", srt_out)
            self.assertIn("2\n00:00:02,000 --> 00:00:03,000\n第三句", srt_out)

            tr_ooo = TranscriptResult(
                provider="dev_stub",
                model="m",
                language="zh",
                text="测试文本",
                segments=[
                    TranscriptSegment(5000, 8000, "第二段"),
                    TranscriptSegment(1000, 3000, "第一段"),
                ],
                duration_ms=0,
            )
            bd = build_video_structural_breakdown(tr_ooo, source_name="x.wav", media_kind="audio")
            self.assertEqual(bd["speaking_rate_chars_per_sec"], 0.0)
            self.assertEqual(bd["sections"][0]["start_ms"], 1000)
            self.assertEqual(bd["sections"][0]["end_ms"], 8000)



    def test_07_round2_adversarial_hardening_regression(self) -> None:
        import os
        from unittest import mock
        from backend.core.telemetry import CostBudgetExceededError
        from backend.ref.analyze_account import (
            RefAnalysisError,
            _dump_writing_style_yaml,
            analyze_account_transcripts,
            parse_transcript_text,
        )
        from backend.ref.analyze_video import analyze_video_file
        from backend.stages.s2_script_compiler import _parse_flat_yaml_mapping

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            tdir = base / "transcripts"
            tdir.mkdir()
            (tdir / "a.txt").write_text("为什么90%的人都误解了这个经济学规律？其实数据说明了一切。", encoding="utf-8")

            # 1. [P1] Lockfile symlink rejected in analyze_account
            out_lock = base / "out_lock"
            out_lock.mkdir()
            victim = base / "victim.txt"
            victim.write_text("ORIGINAL", encoding="utf-8")
            (out_lock / ".knowflow_ref.lock").symlink_to(victim)
            with self.assertRaises(RefAnalysisError) as ctx:
                analyze_account_transcripts(tdir, output_dir=out_lock)
            self.assertEqual(ctx.exception.code, "REF_SYMLINK_FORBIDDEN")

            # 2. [P1] Secret scrubbed in LLM failure message
            class _LeakyLlm:
                def chat_json(self, *args, **kwargs):
                    raise RuntimeError("Auth failed Bearer sk-proj-SUPERSECRETKEY1234567890abcdef")

            with self.assertRaises(RefAnalysisError) as ctx2:
                analyze_account_transcripts(tdir, output_dir=base / "out_llm", llm_client=_LeakyLlm())
            self.assertEqual(ctx2.exception.code, "REF_LLM_ANALYSIS_FAILED")
            self.assertNotIn("sk-proj-SUPERSECRETKEY", ctx2.exception.message)

            # 3. [P2] Subclass of CostBudgetExceededError preserved
            class _SubBudget(CostBudgetExceededError):
                pass

            class _BudgetLlm:
                def chat_json(self, *args, **kwargs):
                    raise _SubBudget(category="llm", operation="ref_analyze_account", spent_usd=0.0, requested_usd=0.05, max_cost_usd=0.01, phase="pre_call_estimate")

            with self.assertRaises(_SubBudget):
                analyze_account_transcripts(tdir, output_dir=base / "out_budget", llm_client=_BudgetLlm())

            # 4. [P2] Unicode line separators cannot inject top-level YAML keys
            raw_yaml = _dump_writing_style_yaml(
                {
                    "schema_version": "1.0",
                    "profile_name": "test",
                    "hook_style": "data_shock",
                    "opening_hooks_sample": ["abc\u2028effective_visual_change_s: 1.0"],
                }
            )
            with mock.patch.dict("sys.modules", {"yaml": None}):
                parsed = _parse_flat_yaml_mapping(raw_yaml, source_name="writing_style.yaml")
            self.assertNotIn("effective_visual_change_s", parsed)

            # 5. [P2] Classic CR-only SRT line endings normalized
            srt_cr = "1\r00:00:00,000 --> 00:00:02,000\r第一句\r\r2\r00:00:02,000 --> 00:00:04,000\r第二句\r"
            self.assertEqual(parse_transcript_text(srt_cr, suffix=".srt"), "第一句\n第二句")

            # 6. [P2] Huge profile_name truncated to <= 64 chars
            res = analyze_account_transcripts(tdir, output_dir=base / "out_prof", profile_name="x" * 500)
            self.assertLessEqual(len(res.profile_name), 64)

            # 7. [P1] Predictable keep_audio .tmp symlink cannot overwrite victim
            vid = base / "-leading_dash.mp4"
            vid.write_bytes(b"fake_mp4")
            out_vid = base / "out_vid"
            out_vid.mkdir()
            victim2 = base / "victim2.txt"
            victim2.write_text("SAFE_CONTENT", encoding="utf-8")
            (out_vid / ".-leading_dash_extracted.wav.tmp").symlink_to(victim2)

            seen_cmds = []

            def _fake_run(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                out_p = Path(cmd[-1])
                out_p.write_bytes(b"RIFF" + b"\x00" * 100)
                return mock.Mock(returncode=0, stdout="", stderr="")

            old_cwd = os.getcwd()
            try:
                os.chdir(base)
                with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                    "subprocess.run", side_effect=_fake_run
                ):
                    analyze_video_file(
                        Path("-leading_dash.mp4"),
                        output_dir=out_vid,
                        asr_backend="dev_stub",
                        keep_audio=True,
                    )
            finally:
                os.chdir(old_cwd)
            self.assertEqual(victim2.read_text(encoding="utf-8"), "SAFE_CONTENT")
            # [P2] Verify ffmpeg -i received resolved absolute path, not leading-dash relative path
            self.assertTrue(seen_cmds)
            i_idx = seen_cmds[0].index("-i")
            self.assertFalse(seen_cmds[0][i_idx + 1].startswith("-"))



    def test_08_external_review_fail_fast_and_yaml_quotes_regression(self) -> None:
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from unittest import mock

        from backend.cli.main import main as cli_main
        from backend.providers.asr.transcribe import TranscriptResult, TranscriptSegment
        from backend.ref.analyze_account import (
            RefAnalysisError,
            analyze_account_transcripts,
            parse_transcript_text,
        )
        from backend.ref.analyze_video import (
            analyze_video_file,
            build_video_structural_breakdown,
            render_transcript_srt,
        )
        from backend.ref.manifest import RefManifestError, scan_and_update_manifest
        from backend.stages.s2_script_compiler import resolve_script_style_config

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            wav = base / "sample.wav"
            wav.write_bytes(b"RIFF" + b"\x00" * 100)

            asr_calls = 0

            class _CountingAsr:
                max_upload_mb = 25.0

                def transcribe(self, *args, **kwargs):
                    nonlocal asr_calls
                    asr_calls += 1
                    return TranscriptResult(
                        provider="counting_stub",
                        model="stub",
                        language="zh",
                        duration_ms=2000,
                        text="测试",
                        segments=[TranscriptSegment(start_ms=0, end_ms=2000, text="测试")],
                    )

            # 1. [P1] Non-existent manifest fails BEFORE calling ASR (asr_calls == 0)
            with self.assertRaises(RefManifestError) as ctx1:
                analyze_video_file(
                    wav,
                    output_dir=base / "out_missing_manifest",
                    asr_provider=_CountingAsr(),
                    manifest_path=base / "does_not_exist.json",
                )
            self.assertEqual(ctx1.exception.code, "REF_MANIFEST_NOT_FOUND")
            self.assertEqual(asr_calls, 0)

            # 2. [P1] Valid manifest + nonexistent item_id fails BEFORE calling ASR (asr_calls == 0)
            scan_dir = base / "materials"
            scan_dir.mkdir()
            (scan_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 100)
            manifest_res = scan_and_update_manifest(scan_dir)
            with self.assertRaises(RefManifestError) as ctx2:
                analyze_video_file(
                    scan_dir / "clip.wav",
                    output_dir=base / "out_bad_item",
                    asr_provider=_CountingAsr(),
                    manifest_path=manifest_res.manifest_path,
                    item_id="item_nonexistent_999",
                )
            self.assertEqual(ctx2.exception.code, "REF_ITEM_NOT_FOUND")
            self.assertEqual(asr_calls, 0)

            # 3. [P2] Pre-existing directory colliding with transcript.json fails BEFORE ASR & emits structured CLI JSON
            out_dir_col = base / "out_dir_collision"
            (out_dir_col / "transcript.json").mkdir(parents=True)
            with self.assertRaises(RefAnalysisError) as ctx3:
                analyze_video_file(
                    wav,
                    output_dir=out_dir_col,
                    asr_provider=_CountingAsr(),
                )
            self.assertEqual(ctx3.exception.code, "REF_INVALID_OUTPUT_PATH")
            self.assertEqual(asr_calls, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "ref",
                        "analyze-video",
                        str(wav),
                        "--output-dir",
                        str(out_dir_col),
                        "--asr-backend",
                        "dev_stub",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error_code"], "REF_INVALID_OUTPUT_PATH")

            # 4. [P2] Target output symlink rejected before ASR
            out_sym = base / "out_sym"
            out_sym.mkdir()
            victim = base / "victim.json"
            victim.write_text("{}", encoding="utf-8")
            (out_sym / "video_analysis.json").symlink_to(victim)
            with self.assertRaises(RefAnalysisError) as ctx4:
                analyze_video_file(wav, output_dir=out_sym, asr_provider=_CountingAsr())
            self.assertEqual(ctx4.exception.code, "REF_SYMLINK_FORBIDDEN")
            self.assertEqual(asr_calls, 0)

            # 5. [P2] Numeric directory name ("12345") survives Stage-2 stdlib YAML fallback as str
            num_dir = base / "12345"
            num_dir.mkdir()
            (num_dir / "ep1.txt").write_text("为什么90%的人都误解了这个规律？其实背后有三个核心原因。", encoding="utf-8")
            prof_dir = base / "prof_12345"
            analyze_account_transcripts(num_dir, output_dir=prof_dir)
            with mock.patch.dict("sys.modules", {"yaml": None}):
                resolved = resolve_script_style_config(profile_dir=prof_dir)
            self.assertEqual(resolved.profile_name, "12345")
            self.assertIsInstance(resolved.profile_name, str)
            self.assertEqual(list(resolved.warnings), [])

            # 6. Round-3 P2 cleanups: >=100h SRT, duck-typed negative SRT clamp, bool duration_ms rejection
            self.assertEqual(
                parse_transcript_text("1\n100:00:01,000 --> 100:00:03,000\n超长视频内容\n", suffix=".srt"),
                "超长视频内容",
            )
            srt_neg = render_transcript_srt([SimpleNamespace(start_ms=-5000, end_ms=-1000, text="负时间戳")])
            self.assertIn("00:00:00,000 --> 00:00:00,001", srt_neg)
            with self.assertRaises(TypeError):
                build_video_structural_breakdown(
                    TranscriptResult(
                        provider="stub",
                        model="stub",
                        language="zh",
                        duration_ms=True,  # type: ignore[arg-type]
                        text="测试",
                        segments=[],
                    ),
                    source_name="x.wav",
                    media_kind="audio",
                )



    def test_09_external_review_fail_fast_orphan_html_and_sections_regression(self) -> None:
        from unittest import mock

        from backend.providers.asr.transcribe import AsrError, OpenAICompatAsrProvider, TranscriptResult
        from backend.ref.analyze_account import parse_transcript_text
        from backend.ref.analyze_video import analyze_video_file, build_video_structural_breakdown

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mp4 = base / "sample.mp4"
            mp4.write_bytes(b"fake_mp4_payload")

            ffmpeg_calls = 0

            def _fake_run(cmd, **kwargs):
                nonlocal ffmpeg_calls
                ffmpeg_calls += 1
                Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 100)
                return mock.Mock(returncode=0, stdout="", stderr="")

            # 1a. [P1] prod=True + dev_stub + keep_audio=True fails BEFORE FFmpeg & leaves ZERO orphan files
            out_prod = base / "out_prod_fail"
            with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                "subprocess.run", side_effect=_fake_run
            ):
                with self.assertRaises(AsrError) as ctx1:
                    analyze_video_file(
                        mp4,
                        output_dir=out_prod,
                        asr_backend="dev_stub",
                        prod=True,
                        keep_audio=True,
                    )
            self.assertEqual(ctx1.exception.code, "DEV_ASR_FORBIDDEN_IN_PROD")
            self.assertEqual(ffmpeg_calls, 0)
            self.assertEqual(list(out_prod.iterdir()) if out_prod.exists() else [], [])

            # 1b. [P1] Missing OpenAI API key + keep_audio=True fails BEFORE FFmpeg & leaves ZERO orphan files
            out_key = base / "out_key_fail"
            provider_no_key = OpenAICompatAsrProvider(api_key="", base_url="https://api.openai.com/v1")
            with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                "subprocess.run", side_effect=_fake_run
            ):
                with self.assertRaises(AsrError) as ctx2:
                    analyze_video_file(
                        mp4,
                        output_dir=out_key,
                        asr_provider=provider_no_key,
                        keep_audio=True,
                    )
            self.assertEqual(ctx2.exception.code, "ASR_API_KEY_MISSING")
            self.assertEqual(ffmpeg_calls, 0)
            self.assertEqual(list(out_key.iterdir()) if out_key.exists() else [], [])

            # 1c. [P1] Upstream transcribe failure with keep_audio=True leaves ZERO orphan audio/lock in out_dir
            class _FailingAsr:
                dev_only = False
                max_upload_mb = 25.0

                def transcribe(self, *args, **kwargs):
                    raise AsrError("ASR_UPSTREAM_500", "simulated upstream failure")

            out_up = base / "out_upstream_fail"
            with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                "subprocess.run", side_effect=_fake_run
            ):
                with self.assertRaises(AsrError) as ctx3:
                    analyze_video_file(
                        mp4,
                        output_dir=out_up,
                        asr_provider=_FailingAsr(),
                        keep_audio=True,
                    )
            self.assertEqual(ctx3.exception.code, "ASR_UPSTREAM_500")
            self.assertEqual(ffmpeg_calls, 1)
            self.assertEqual(list(out_up.iterdir()) if out_up.exists() else [], [])

            # 2. [P2] SRT/VTT preserves < ... > math/science inequalities while still stripping HTML & VTT tags
            srt_math = (
                "1\n00:00:00,000 --> 00:00:04,000\n"
                "<i>当温度 < 0℃ 且湿度 > 80% 时，水就会结冰。</i>\n\n"
                "2\n00:00:04,000 --> 00:00:08,000\n"
                "<v.loud 旁白>当 <00:00:05.200>GDP 增速 < 3% 且 CPI > 2% 时。<c.yellow>注意看数据</c></v>\n"
            )
            parsed_math = parse_transcript_text(srt_math, suffix=".vtt")
            self.assertIn("当温度 < 0℃ 且湿度 > 80% 时，水就会结冰。", parsed_math)
            self.assertIn("当 GDP 增速 < 3% 且 CPI > 2% 时。注意看数据", parsed_math)
            self.assertNotIn("<i>", parsed_math)
            self.assertNotIn("<c.yellow>", parsed_math)
            self.assertNotIn("<00:00:05.200>", parsed_math)

            # 3. [P3] build_video_structural_breakdown synthesizes fallback hook section when segments=[] and text non-empty
            bd = build_video_structural_breakdown(
                TranscriptResult(
                    provider="custom",
                    model="m1",
                    language="zh",
                    duration_ms=12000,
                    text="只有纯文本没有分段，但内容包含90%的核心结论。",
                    segments=[],
                ),
                source_name="plain.wav",
                media_kind="audio",
            )
            self.assertEqual(len(bd["sections"]), 1)
            self.assertEqual(bd["sections"][0]["section_id"], "hook")
            self.assertEqual(bd["sections"][0]["start_ms"], 0)
            self.assertEqual(bd["sections"][0]["end_ms"], 12000)


if __name__ == "__main__":
    unittest.main()
