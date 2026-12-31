"""Milestone 1-1 (`backend/core/tn.py` & `backend/stages/s2_script_compiler.py`) contract tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.cli.main import main as cli_main
from backend.core.tn import compile_beat_text, load_polyphone_lexicon
from backend.providers.llm.openai_compat import OpenAICompatClient
from backend.stages.s2_script_compiler import (
    ScriptCompileError,
    compile_script_file,
    compile_script_markdown,
    generate_script_draft,
    parse_script_markdown,
    patch_beat_in_markdown,
)

SAMPLE_SCRIPT_MD = """# 测试科普脚本

<!-- 全局备注：不可在 Auto-Repair 时丢失 -->

## Chapter [ch01] 丝绸之路与西域古国

### Beat [b01]
<!-- 创作者手写注释：这里要强调公元前到公元跨度 -->
公元前221年-公元220年之间，张骞出使大宛与龟兹，带来了重要的历史变化与文化交流。

### Beat [b02]
2025年，{{say:2025元|两千零二十五元}}的调研预算支持了团队在温度-10℃~-5℃的高原观测。

## Chapter [ch02] 历史人物与发音校验

### Beat [b01]
春秋时期的{{pron:重耳|chong2 er3}}流亡十九年，最终回到晋国成就霸业，影响了整个时代的格局。
"""


class TestM11ScriptCompiler(unittest.TestCase):
    def test_tn_bce_to_ad_and_temp_range_and_packaged_lexicon(self) -> None:
        lex = load_polyphone_lexicon()
        self.assertIn("大宛", lex)
        self.assertIn("龟兹", lex)

        b1 = compile_beat_text(
            "公元前221年-公元220年，温度-10℃~-5℃，张骞出使大宛。",
            chapter_id="ch01",
            beat_id="b01",
            lexicon=lex,
        )
        self.assertIn("公元前二二一年到公元二二零年", b1.spoken)
        self.assertIn("负十摄氏度到负五摄氏度", b1.spoken)
        self.assertNotIn("-", b1.spoken)
        self.assertNotIn("~", b1.spoken)
        self.assertEqual(len(b1.pron_overrides), 1)
        self.assertEqual(b1.pron_overrides[0].target, "大宛")
        self.assertEqual(b1.pron_overrides[0].syllables, ("da4", "yuan1"))

    def test_style_profile_precedence_and_floor_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "prof_fast"
            prof.mkdir()
            (prof / "writing_style.yaml").write_text(
                "target_chars_per_sec: 5.2\nhook_style: 悬念开场\n", encoding="utf-8"
            )
            (prof / "visual_rhythm.yaml").write_text(
                "estimated_visual_change_s: 2.0\n", encoding="utf-8"
            )

            res, _ = compile_script_markdown(
                SAMPLE_SCRIPT_MD,
                job_id="j_prof",
                style_profile_dir=prof,
                cli_style_overrides={"target_chars_per_sec": 4.8},
            )
            # CLI overrides profile (4.8 beats 5.2)
            self.assertEqual(res.style_config.target_chars_per_sec, 4.8)
            # Profile 2.0s is clamped to 3.5s floor
            self.assertEqual(res.style_config.effective_visual_change_s, 3.5)
            self.assertTrue(res.style_config.rhythm_clamped_to_floor)
            self.assertTrue(any("RHYTHM_CLAMPED_TO_FLOOR" in w for w in res.warnings))
            self.assertEqual(res.style_config.hook_style, "悬念开场")

    def test_parser_strict_syntax_validation(self) -> None:
        with self.assertRaises(ScriptCompileError):
            parse_script_markdown("### Beat [b01]\n孤儿台词没有章节标题。")
        with self.assertRaises(ScriptCompileError):
            parse_script_markdown("## Chapter [ch01] 空章\n## Chapter [ch02] 正常\n### Beat [b01]\n正常句子。")
        with self.assertRaises(ScriptCompileError):
            parse_script_markdown(
                "## Chapter [ch01]\n### Beat [b01]\n第一句。\n### Beat [b01]\n重复编号。"
            )
        with self.assertRaises(ScriptCompileError):
            parse_script_markdown("## Chapter [bad_id]\n### Beat [b01]\n非法章号。")

    def test_short_beat_gate_allow_fast_and_comment_preserving_auto_repair(self) -> None:
        short_md = (
            "## Chapter [ch01] 短句测试\n\n"
            "### Beat [b01]\n"
            "<!-- 重要注释：请务必保留这一行 -->\n"
            "太短了。\n\n"
            "### Beat [b02]\n"
            "<!-- allow_fast: true -->\n"
            "快切镜头。\n"
        )
        # 1. Default fails fast on b01 (< 3.5s)
        with self.assertRaises(ScriptCompileError) as ctx:
            compile_script_markdown(short_md, job_id="j_short")
        self.assertEqual(ctx.exception.beat_id, "b01")

        # 2. --allow-fast-beat passes both
        res_fast, _ = compile_script_markdown(short_md, job_id="j_short", allow_fast_beat=True)
        self.assertTrue(res_fast.artifact["chapters"][0]["beats"][0]["allow_fast"])
        self.assertTrue(res_fast.artifact["chapters"][0]["beats"][1]["allow_fast"])

        # 3. Comment-preserving single-Beat Auto-Repair (retry 1 still short -> retry 2 succeeds)
        calls = {"n": 0}

        def repair_transport(req, timeout_s):
            calls["n"] += 1
            if calls["n"] == 1:
                text = "还是有点短。"
            else:
                text = "这是一段经过自动扩写后的完整中文口播解说，用于确保分镜画面至少停留三点五秒以上。"
            body = {
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            }
            return 200, json.dumps(body, ensure_ascii=False).encode("utf-8")

        llm = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            transport=repair_transport,
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "02_script.md"
            src.write_text(short_md, encoding="utf-8")
            res = compile_script_file(
                src,
                job_id="j_repair",
                auto_repair=True,
                llm_client=llm,
                save_backup=True,
            )
            self.assertEqual(calls["n"], 2)
            self.assertEqual(res.repaired_beats, ["ch01/b01"])
            self.assertTrue((Path(td) / "02_script.md.bak").exists())
            self.assertTrue((Path(td) / "02_script_compiled.json").exists())

            updated_md = src.read_text(encoding="utf-8")
            # User comment & b02 preserved verbatim!
            self.assertIn("<!-- 重要注释：请务必保留这一行 -->", updated_md)
            self.assertIn("<!-- allow_fast: true -->", updated_md)
            self.assertIn("快切镜头。", updated_md)
            # source_sha256 matches the repaired on-disk 02_script.md
            import hashlib

            self.assertEqual(
                res.artifact["source_sha256"],
                hashlib.sha256(updated_md.encode("utf-8")).hexdigest(),
            )

        # 4. Fail-closed after max_retries=2 exhausted
        bad_llm = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            transport=lambda req, t: (
                200,
                b'{"choices":[{"message":{"content":"\xe4\xbb\x8d\xe7\x84\xb6\xe5\xa4\xaa\xe7\x9f\xad"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}',
            ),
        )
        with self.assertRaises(ScriptCompileError):
            compile_script_markdown(
                short_md,
                job_id="j_fail",
                auto_repair=True,
                llm_client=bad_llm,
                max_repair_retries=2,
            )

    def test_audio_hash_decoupled_from_comments_and_cli_compile_script(self) -> None:
        res1, _ = compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="j1", voice_id="v1", speed=1.0)
        # Adding a comment changes source_sha256, NOT chapter audio_hash
        commented_md = SAMPLE_SCRIPT_MD + "\n<!-- 新增排版备注，不影响语音 -->\n"
        res2, _ = compile_script_markdown(commented_md, job_id="j1", voice_id="v1", speed=1.0)
        self.assertNotEqual(res1.artifact["source_sha256"], res2.artifact["source_sha256"])
        self.assertEqual(
            res1.artifact["chapters"][0]["audio_hash"],
            res2.artifact["chapters"][0]["audio_hash"],
        )
        # Changing voice_id or speed DOES change audio_hash
        res3, _ = compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="j1", voice_id="v2", speed=1.0)
        self.assertNotEqual(
            res1.artifact["chapters"][0]["audio_hash"],
            res3.artifact["chapters"][0]["audio_hash"],
        )
        # TN summary table includes both auto TN and {{say:...}}
        self.assertIn("公元前221年-公元220年", res1.tn_summary)
        self.assertIn("2025元", res1.tn_summary)
        self.assertIn("say_override", res1.tn_summary)

        # CLI compile-script end-to-end
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "02_script.md"
            src.write_text(SAMPLE_SCRIPT_MD, encoding="utf-8")
            rc = cli_main(["compile-script", str(src), "--json"])
            self.assertEqual(rc, 0)
            out_json = Path(td) / "02_script_compiled.json"
            self.assertTrue(out_json.exists())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed["chapters"]), 2)

    def test_generate_script_draft_and_forbid_provider_tags(self) -> None:
        mock_md = (
            "## Chapter [ch01] 生成测试\n\n"
            "### Beat [b01]\n"
            "这是一段由模型生成的二十字以上科普开场口播脚本内容。\n"
        )
        llm = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            transport=lambda req, t: (
                200,
                json.dumps(
                    {
                        "choices": [{"message": {"content": mock_md}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 40},
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
            ),
        )
        draft = generate_script_draft("原始素材：黑洞引力透镜效应。", llm_client=llm, topic_title="黑洞")
        res, _ = compile_script_markdown(draft, job_id="j_gen")
        self.assertEqual(len(res.artifact["chapters"]), 1)

        bad_tag_md = (
            "## Chapter [ch01] 非法标签\n"
            "### Beat [b01]\n"
            "这里夹带了非法厂商标签<|phoneme_start|>chong2<|phoneme_end|>绝对不能通过编译。\n"
        )
        with self.assertRaises(ScriptCompileError):
            compile_script_markdown(bad_tag_md, job_id="j_bad_tag")


    def test_fuzz_regressions_tn_and_compiler_hardening(self) -> None:
        from backend.core.tn import (
            _split_yaml_inline_list,
            _strip_yaml_inline_comment,
            _unquote_yaml_scalar,
            count_spoken_chars,
            detect_review_polyphones,
            format_tn_summary,
        )

        # 1. Per-beat detect_review_polyphones (does not suppress across beats)
        b1 = compile_beat_text("重新开始", chapter_id="ch01", beat_id="b01")
        b2 = compile_beat_text("重要问题", chapter_id="ch01", beat_id="b02")
        self.assertEqual(detect_review_polyphones([b1, b2]), ["ch01/b01:重", "ch01/b02:重"])

        # 2. TN spaced ranges, mismatched temp units, X-100%, invalid dates, millennium, CJK Ext B
        self.assertEqual(compile_beat_text("10℃ - 20℉", chapter_id="ch01", beat_id="b01").spoken, "十摄氏度到二十华氏度")
        self.assertEqual(compile_beat_text("10% - 20%", chapter_id="ch01", beat_id="b01").spoken, "百分之十到百分之二十")
        self.assertEqual(compile_beat_text("X-100%", chapter_id="ch01", beat_id="b01").spoken, "X负百分之一百")
        self.assertEqual(compile_beat_text("GDP-5%，YoY-1.5%，X-100", chapter_id="ch01", beat_id="b01").spoken, "GDP负百分之五，YoY负百分之一点五，X-100")
        self.assertEqual(compile_beat_text("2025/02/30", chapter_id="ch01", beat_id="b01").spoken, "2025/02/30")
        self.assertEqual(compile_beat_text("公元前1000年", chapter_id="ch01", beat_id="b01").spoken, "公元前一千年")
        self.assertEqual(compile_beat_text("公元前100年-公元50年，跨度达150年", chapter_id="ch01", beat_id="b01").spoken, "公元前一百年到公元五十年，跨度达一百五十年")
        self.assertEqual(count_spoken_chars("\U00020000\U00020001"), 2)
        with self.assertRaises(ValueError):
            compile_beat_text("{{say:a|b\nc}}", chapter_id="ch01", beat_id="b01")

        # 3. YAML fallback helpers handle escaped quotes & reject unclosed/empty slots
        self.assertEqual(_strip_yaml_inline_comment('"a\\" # keep" # drop'), '"a\\" # keep"')
        self.assertEqual(_unquote_yaml_scalar('"a\\"b"'), 'a"b')
        self.assertEqual(_split_yaml_inline_list('["a\\"b", "c"]'), ['a"b', "c"])
        with self.assertRaises(ValueError):
            _split_yaml_inline_list("[a, b")
        with self.assertRaises(ValueError):
            _split_yaml_inline_list("[a, , b]")

        # 4. BOM + CRLF + multi-line comments + heading-line allow_fast + unclosed comment guard
        bom_crlf_md = (
            "\ufeff<!--\r\n## Chapter [ch99] Fake\r\n### Beat [b99]\r\n-->\r\n"
            "## Chapter [ch01] 标题\r\n"
            "### Beat [b01] <!-- allow_fast: true -->\r\n"
            "foo <!-- start\r\nmiddle --> bar\r\n"
        )
        chapters = parse_script_markdown(bom_crlf_md)
        self.assertEqual(len(chapters), 1)
        self.assertTrue(chapters[0].beats[0].allow_fast)
        patched = patch_beat_in_markdown(
            bom_crlf_md,
            chapter_id="ch01",
            beat_id="b01",
            new_body_text="替换后的新口播内容。",
        )
        self.assertTrue(patched.startswith("\ufeff"))
        self.assertIn("\r\n", patched)
        self.assertIn("<!-- start\r\nmiddle -->", patched)

        with self.assertRaises(ScriptCompileError):
            parse_script_markdown("## Chapter [ch01] T\n### Beat [b01]\n正文\n<!-- unclosed\n## Chapter [ch02]\n")

        # 5. Transactional disk safety on failed repair + retry-1 injection recovery on retry-2
        short_md = "## Chapter [ch01] T\n### Beat [b01]\n太短。\n"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "02_script.md"
            src.write_text(short_md, encoding="utf-8")

            # Retry 1 injects heading -> Retry 2 recovers cleanly!
            seq = [
                "前文\n### Beat [b02]\n注入假节拍",
                "这是一段经过第二轮安全修复后的完整科普口播文本，满足三点五秒最低时长要求。",
            ]
            idx = {"i": 0}

            def seq_transport(req, t):
                txt = seq[idx["i"]]
                idx["i"] += 1
                return 200, json.dumps(
                    {"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
                    ensure_ascii=False,
                ).encode("utf-8")

            llm_recover = OpenAICompatClient(
                api_key="",
                base_url="http" + "://127.0.0.1:11434/v1",
                transport=seq_transport,
            )
            res_ok = compile_script_file(src, job_id="j_rec", auto_repair=True, llm_client=llm_recover, max_repair_retries=2)
            self.assertEqual(idx["i"], 2)
            self.assertEqual(res_ok.repaired_beats, ["ch01/b01"])

            # Failed repair leaves disk untouched (transactional)
            src.write_text(short_md, encoding="utf-8")
            llm_fail = OpenAICompatClient(
                api_key="",
                base_url="http" + "://127.0.0.1:11434/v1",
                transport=lambda req, t: (
                    200,
                    json.dumps(
                        {"choices": [{"message": {"content": "还是短"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}},
                        ensure_ascii=False,
                    ).encode("utf-8"),
                ),
            )
            with self.assertRaises(ScriptCompileError):
                compile_script_file(src, job_id="j_tx", auto_repair=True, llm_client=llm_fail, save_backup=True)
            self.assertEqual(src.read_text(encoding="utf-8"), short_md)
            self.assertFalse((Path(td) / "02_script.md.bak").exists())

        # 6. Strict validation on speed / job_id / max_repair_retries
        for bad_speed in (0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="j_spd", speed=bad_speed)
        with self.assertRaises(ValueError):
            compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="   ")
        with self.assertRaises(ValueError):
            compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="j_ret", max_repair_retries=True)

    def test_review_fixes_default_3500ms_gate_stray_beat_and_tag_preservation(self) -> None:
        # 1. Default hard gate is 3.5s (17 chars @ 4.8 chars/s), NOT 4.5s (22 chars)!
        # 18 Han chars -> round(18/4.8 * 1000) = 3750ms >= 3500ms -> MUST PASS by default
        md_18 = "## Chapter [ch01] 门禁测试\n### Beat [b01]\n一二三四五六七八九十一二三四五六七八。\n"
        res_18, _ = compile_script_markdown(md_18, job_id="j_3500")
        self.assertEqual(res_18.artifact["chapters"][0]["beats"][0]["est_dur_ms"], 3750)

        # Explicit --min-visual-change-s 4.5 raises the gate to 4500ms and rejects 3750ms
        with self.assertRaises(ScriptCompileError):
            compile_script_markdown(
                md_18,
                job_id="j_4500",
                cli_style_overrides={"estimated_visual_change_s": 4.5},
            )

        # 2. Mistyped `## Beat [b01]` or stray narration inside Chapter raises ScriptCompileError (never silently dropped)
        mistyped_md = (
            "## Chapter [ch01] 误写井号\n"
            "## Beat [b01]\n"
            "这条台词绝对不能被静默吞掉。\n"
            "### Beat [b02]\n"
            "一二三四五六七八九十一二三四五六七八。\n"
        )
        with self.assertRaises(ScriptCompileError) as ctx_typo:
            parse_script_markdown(mistyped_md)
        self.assertEqual(ctx_typo.exception.chapter_id, "ch01")
        self.assertEqual(ctx_typo.exception.line_no, 2)

        # 3. Auto-Repair rejects LLM output that drops original {{pron:...}} / {{say:...}} tags and retries
        tagged_short = (
            "## Chapter [ch01] 标签保护\n"
            "### Beat [b01]\n"
            "{{pron:重耳|chong2 er3}}流亡多年。\n"
        )
        replies = [
            # Retry 1 drops {{pron:重耳|chong2 er3}} -> MUST be rejected!
            "春秋时期的晋文公流亡多年，最终回到晋国成就了一番霸业。",
            # Retry 2 preserves {{pron:重耳|chong2 er3}} -> PASS!
            "春秋时期的{{pron:重耳|chong2 er3}}流亡十九年，最终回到晋国成就一番霸业。",
        ]
        state = {"i": 0}

        def tag_transport(req, t):
            content = replies[state["i"]]
            state["i"] += 1
            return 200, json.dumps(
                {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}},
                ensure_ascii=False,
            ).encode("utf-8")

        llm = OpenAICompatClient(
            api_key="",
            base_url="http" + "://127.0.0.1:11434/v1",
            transport=tag_transport,
        )
        res_tag, final_md = compile_script_markdown(
            tagged_short,
            job_id="j_tag",
            auto_repair=True,
            llm_client=llm,
            max_repair_retries=2,
        )
        self.assertEqual(state["i"], 2)
        self.assertIn("{{pron:重耳|chong2 er3}}", final_md)
        self.assertEqual(res_tag.artifact["chapters"][0]["beats"][0]["pron_overrides"][0]["target"], "重耳")

    def test_external_review_round2_5_fixes(self) -> None:
        # 1. Heading-line-started multi-line HTML comment: must not leak into raw_text or corrupt file on patch
        md_hdr_comment = (
            "## Chapter [ch01] 测试\n"
            "### Beat [b01] <!-- header comment\n"
            "line 2 comment -->\n"
            "短句。\n"
        )
        chs = parse_script_markdown(md_hdr_comment)
        self.assertEqual(chs[0].beats[0].raw_text, "短句。")
        self.assertTrue(chs[0].beats[0].heading_opens_comment)

        patched = patch_beat_in_markdown(
            md_hdr_comment,
            chapter_id="ch01",
            beat_id="b01",
            new_body_text="这是一句修复后的完整旁白，长度足以满足三点五秒门禁。",
        )
        self.assertIn("<!-- header comment", patched)
        self.assertIn("line 2 comment -->", patched)
        reparsed = parse_script_markdown(patched)
        self.assertEqual(
            reparsed[0].beats[0].raw_text,
            "这是一句修复后的完整旁白，长度足以满足三点五秒门禁。",
        )

        # Also check allow_fast inside heading-started multi-line comment + inline text after -->
        md_hdr_fast = (
            "## Chapter [ch01] 测试\n"
            "### Beat [b01] <!-- allow_fast: true\n"
            "line 2 --> 紧跟短句。\n"
        )
        chs_fast = parse_script_markdown(md_hdr_fast)
        self.assertTrue(chs_fast[0].beats[0].allow_fast)
        self.assertEqual(chs_fast[0].beats[0].raw_text, "紧跟短句。")

        # 2. Multi-line Beat join inserts single space across ASCII alnum boundaries only
        md_multiline = (
            "## Chapter [ch01] 测试\n"
            "### Beat [b01]\n"
            "今天我们来聊一聊大语言模型 GPT\n"
            "model 在 2026\n"
            "year 的推理能力提升，\n"
            "以及它的架构特点。\n"
        )
        chs_ml = parse_script_markdown(md_multiline)
        self.assertEqual(
            chs_ml[0].beats[0].raw_text,
            "今天我们来聊一聊大语言模型 GPT model 在 2026 year 的推理能力提升，以及它的架构特点。",
        )

        # 3. --speed scales est_dur_ms and 3.5s gate consistently with audio_hash
        md_18 = (
            "## Chapter [ch01] 语速测试\n"
            "### Beat [b01]\n"
            "今天我们来聊聊太阳系八大行星的秘密吧。\n"
        )
        res_1x, _ = compile_script_markdown(md_18, job_id="speed_1x", speed=1.0)
        b_1x = res_1x.artifact["chapters"][0]["beats"][0]
        self.assertEqual(b_1x["est_dur_ms"], 3750)
        with self.assertRaises(ScriptCompileError) as ctx_2x:
            compile_script_markdown(md_18, job_id="speed_2x", speed=2.0)
        self.assertIn("BEAT_TOO_SHORT", str(ctx_2x.exception))
        self.assertIn("1875ms", str(ctx_2x.exception))
        res_2x_fast, _ = compile_script_markdown(
            md_18, job_id="speed_2x_fast", speed=2.0, allow_fast_beat=True
        )
        self.assertEqual(res_2x_fast.artifact["chapters"][0]["beats"][0]["est_dur_ms"], 1875)
        self.assertNotEqual(
            res_1x.artifact["chapters"][0]["audio_hash"],
            res_2x_fast.artifact["chapters"][0]["audio_hash"],
        )

        # 4. visual_rhythm.yaml target_beat_min_s < 3.5 triggers RHYTHM_CLAMPED_TO_FLOOR without brain-split
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "fast_prof"
            prof.mkdir()
            (prof / "visual_rhythm.yaml").write_text("target_beat_min_s: 2.0\n", encoding="utf-8")
            res_clamp, _ = compile_script_markdown(
                md_18, job_id="clamp_alias", style_profile_dir=prof
            )
            self.assertEqual(res_clamp.style_config.effective_visual_change_s, 3.5)
            self.assertTrue(res_clamp.style_config.rhythm_clamped_to_floor)
            self.assertTrue(any("RHYTHM_CLAMPED_TO_FLOOR" in w for w in res_clamp.warnings))

        # 5. CLI exposes --auto-repair, --max-repair-retries, --no-backup
        from backend.cli.main import build_parser

        ns = build_parser().parse_args(
            [
                "compile-script",
                "02_script.md",
                "--auto-repair",
                "--max-repair-retries",
                "3",
                "--no-backup",
            ]
        )
        self.assertTrue(ns.auto_repair)
        self.assertEqual(ns.max_repair_retries, 3)
        self.assertTrue(ns.no_backup)

    def test_external_review_round3_cost_guard_cli_runtime_error_and_normalized_tags(self) -> None:
        import io
        import os
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from backend.cli.main import build_parser, main as cli_main

        # 1. CLI exposes --max-cost-usd
        ns = build_parser().parse_args(
            ["compile-script", "02_script.md", "--auto-repair", "--max-cost-usd", "0.05"]
        )
        self.assertEqual(ns.max_cost_usd, 0.05)

        # 2. Missing OPENAI_API_KEY / CostBudgetExceededError returns exit code 1 with clean ERROR (no traceback)
        with tempfile.TemporaryDirectory() as td:
            md_path = Path(td) / "short.md"
            md_path.write_text("## Chapter [ch01] 短句\n### Beat [b01]\n太短了。\n", encoding="utf-8")
            buf = io.StringIO()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENAI_BASE_URL": "https://api.openai.com/v1"}, clear=False):
                with redirect_stdout(buf):
                    rc = cli_main(["compile-script", str(md_path), "--auto-repair", "--max-cost-usd", "0.05"])
            self.assertEqual(rc, 1)
            self.assertIn("ERROR:", buf.getvalue())
            self.assertIn("OPENAI_API_KEY", buf.getvalue())

            # Budget circuit breaker (0.0 USD) blocks before HTTP call and exits cleanly with code 1
            buf2 = io.StringIO()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-1234567890", "OPENAI_BASE_URL": "https://api.openai.com/v1"}, clear=False):
                with redirect_stdout(buf2):
                    rc2 = cli_main(["compile-script", str(md_path), "--auto-repair", "--max-cost-usd", "0.0"])
            self.assertEqual(rc2, 1)
            self.assertIn("ERROR:", buf2.getvalue())

        def _fake_llm_client(responses: list[str]) -> OpenAICompatClient:
            it = iter(responses)

            def _transport(_req, _timeout):
                content = next(it)
                payload = {
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                }
                return 200, json.dumps(payload).encode("utf-8")

            return OpenAICompatClient(api_key="sk-test-123", transport=_transport)

        # 3. Auto-Repair allows harmless whitespace/NFKC normalization of inline tags while rejecting semantic drops
        md_norm = (
            "## Chapter [ch01] 规范化\n"
            "### Beat [b01]\n"
            "{{pron:重耳|chong2  er3}}和{{say:２０２５| 二零二五}}。\n"
        )
        ok_client = _fake_llm_client([
            "今天我们来讲述{{pron:重耳|chong2 er3}}和{{say:2025|二零二五}}之间跨越千年的历史对比故事。"
        ])
        res_ok, _ = compile_script_markdown(
            md_norm,
            job_id="norm_tag_ok",
            auto_repair=True,
            llm_client=ok_client,
        )
        self.assertEqual(res_ok.repaired_beats, ["ch01/b01"])

        bad_client = _fake_llm_client([
            "今天我们来讲述{{pron:重耳|zhong4 er3}}和{{say:2025|二零二五}}之间跨越千年的历史对比故事。",
            "今天我们来讲述{{pron:重耳|zhong4 er3}}和{{say:2025|二零二五}}之间跨越千年的历史对比故事。",
        ])
        with self.assertRaises(ScriptCompileError) as ctx_bad:
            compile_script_markdown(
                md_norm,
                job_id="norm_tag_bad",
                auto_repair=True,
                llm_client=bad_client,
            )
        self.assertIn("dropped required inline tag", str(ctx_bad.exception))

if __name__ == "__main__":
    unittest.main()
