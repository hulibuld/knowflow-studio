"""Unit and adversarial edge-case tests for Spike 0 S0-1."""

from __future__ import annotations

import unittest

from .run_s0_1 import DEFAULT_LEXICON, _call_fish_audio_tts, run_s0_1
from .span_align import AlignerToken, SpanAlignInput, align_chapter_spans, normalize_aligner_tokens
from .srt_export import build_beat_srt, format_srt_timestamp
from .tn import PronOverride, compile_beat_text, int_to_zh, load_polyphone_lexicon, number_to_zh
from .tts_format import format_beat_for_fish


class TestS01Contracts(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = load_polyphone_lexicon(DEFAULT_LEXICON)

    def test_tn_large_numbers_and_edge_cases(self) -> None:
        self.assertEqual(int_to_zh(10**12), "一万亿")
        self.assertEqual(int_to_zh(1234500000000), "一万二千三百四十五亿")
        self.assertEqual(int_to_zh(10010), "一万零一十")
        self.assertEqual(int_to_zh(100000010), "一亿零一十")
        self.assertEqual(int_to_zh(20000), "两万")
        self.assertEqual(int_to_zh(200000000), "两亿")
        self.assertEqual(int_to_zh(100000000), "一亿")
        self.assertEqual(int_to_zh(100010001), "一亿零一万零一")
        self.assertEqual(number_to_zh("007"), "零零七")
        self.assertEqual(number_to_zh("0.05"), "零点零五")
        self.assertEqual(number_to_zh(".5"), "零点五")
        self.assertEqual(number_to_zh("+3.5"), "正三点五")
        self.assertEqual(number_to_zh("1,234,567"), "一百二十三万四千五百六十七")

    def test_tn_historical_3digit_years_fullwidth_emdash_neg_ranges_and_ascii_tech(self) -> None:
        beat = compile_beat_text(
            "755年安史之乱与960年陈桥兵变间隔约200年；２０２０—２０２５年增速-10~-5%，区间3～5倍，"
            "售价1000-2000元，使用ＧＰＴ-４o、Qwen3-0.6B与UTF-8编码，不可汗流浃背但可汗亲征。",
            chapter_id="ch01",
            beat_id="b01",
            lexicon=self.lexicon,
        )
        self.assertIn("七五五年", beat.spoken)
        self.assertIn("九六零年", beat.spoken)
        self.assertIn("两百年", beat.spoken)
        self.assertIn("二零二零到二零二五年", beat.spoken)
        self.assertIn("负百分之十到负百分之五", beat.spoken)
        self.assertIn("三到五倍", beat.spoken)
        self.assertIn("一千到两千元", beat.spoken)
        self.assertIn("GPT-4o", beat.spoken)
        self.assertIn("Qwen3-0.6B", beat.spoken)
        self.assertIn("UTF-8", beat.spoken)
        pron_spans = [s for s in beat.spans if s.pron_override is not None]
        self.assertEqual(len(pron_spans), 1)
        self.assertEqual(pron_spans[0].display_text, "可汗")
        self.assertEqual("".join(s.display_text for s in beat.spans), beat.display)
        self.assertEqual("".join(s.spoken_text for s in beat.spans), beat.spoken)

    def test_tn_round2_audit_regressions(self) -> None:
        beat = compile_beat_text(
            "2025年3月同比＋１５％，2025-03-01发布03/01快报，公元前221-前206年与公元前221年-公元前206年，"
            "2025年——2026年区间1,000-2,000元，误差.5且HTTP/1.1与192.168.1.1及1.2.3保持原样，2025年——这一年。",
            chapter_id="ch01",
            beat_id="b01",
            lexicon=self.lexicon,
        )
        self.assertIn("二零二五年三月", beat.spoken)
        self.assertIn("正百分之十五", beat.spoken)
        self.assertIn("二零二五年三月一日", beat.spoken)
        self.assertIn("三月一日快报", beat.spoken)
        self.assertIn("公元前二二一到前二零六年", beat.spoken)
        self.assertIn("公元前二二一年到公元前二零六年", beat.spoken)
        self.assertIn("二零二五年到二零二六年", beat.spoken)
        self.assertIn("二零二五年——这一年", beat.spoken)
        self.assertIn("一千到两千元", beat.spoken)
        self.assertIn("误差零点五", beat.spoken)
        self.assertIn("HTTP/1.1", beat.spoken)
        self.assertIn("192.168.1.1", beat.spoken)
        self.assertIn("1.2.3", beat.spoken)

    def test_tn_external_review_4_bugs(self) -> None:
        # Bug 1: year_range + month (2020-2025年3月) must NOT degrade to cardinal numbers
        b1 = compile_beat_text("2020-2025年3月数据增长", chapter_id="ch01", beat_id="b01")
        self.assertEqual(b1.spoken, "二零二零到二零二五年三月数据增长")

        # Bug 2: duration-context years (统治了276年 / 历时150年 / 距今1000年) read as cardinals
        b2 = compile_beat_text("明朝统治了276年，历时150年，距今1000年", chapter_id="ch01", beat_id="b02")
        self.assertEqual(b2.spoken, "明朝统治了两百七十六年，历时一百五十年，距今一千年")

        # Bug 3: exclude_contexts must require overlap (可汗出汗了 must NOT exclude 可汗)
        b3 = compile_beat_text("可汗出汗了", chapter_id="ch01", beat_id="b03", lexicon=self.lexicon)
        self.assertEqual([p.target for p in b3.pron_overrides], ["可汗"])

        # Bug 4: ascii_tech must not swallow GDP-5%, and common units ℃/km²/m² expand cleanly
        b4 = compile_beat_text("GDP-5%的波动，气温30℃，面积500km²与120m²", chapter_id="ch01", beat_id="b04")
        self.assertEqual(b4.spoken, "GDP负百分之五的波动，气温三十摄氏度，面积五百平方千米与一百二十平方米")

    def test_tn_executable_fuzz_audit_regressions(self) -> None:
        # P0-1: ascii_tech backtracking trap on decimal signed percentages (YoY-1.5%, CPI-1.2%)
        b1 = compile_beat_text("营收YoY-1.5%，CPI-1.2%，QoQ-0.8%，PE-12.5%", chapter_id="ch01", beat_id="b01")
        self.assertEqual(
            b1.spoken,
            "营收YoY负百分之一点五，CPI负百分之一点二，QoQ负百分之零点八，PE负百分之十二点五",
        )
        # P0-2: zero-padded YYYY-MM date (2025-03) must not degrade to num_range
        b2 = compile_beat_text("统计周期2025-03，对比2025-12-31", chapter_id="ch01", beat_id="b02")
        self.assertEqual(b2.spoken, "统计周期二零二五年三月，对比二零二五年十二月三十一日")
        # P1-1: 公元300年 / 公元200年 must read digit-by-digit rather than duration
        b3 = compile_beat_text("公元300年与公元200年，但间隔约200年", chapter_id="ch01", beat_id="b03")
        self.assertEqual(b3.spoken, "公元三零零年与公元二零零年，但间隔约两百年")
        # P1-2: m³ / km/h / m/s units
        b4 = compile_beat_text("水库库容50m³，高铁时速350km/h，声速340m/s", chapter_id="ch01", beat_id="b04")
        self.assertEqual(b4.spoken, "水库库容五十立方米，高铁时速三百五十千米每小时，声速三百四十米每秒")

    def test_three_token_beat_double_outlier_demotion(self) -> None:
        spans = [
            SpanAlignInput("b01_s0", "b01", "甲乙丙丁", "甲乙丙丁"),
            SpanAlignInput("b02_s0", "b02", "戊己庚", "戊己庚"),
            SpanAlignInput("b03_s0", "b03", "辛壬癸子", "辛壬癸子"),
        ]
        tokens = [
            AlignerToken("甲", 0, 200),
            AlignerToken("乙", 200, 400),
            AlignerToken("丙", 400, 600),
            AlignerToken("丁", 600, 800),
            AlignerToken("戊", 900, 1100),
            AlignerToken("己", 1200, 21200),   # stretched outlier (dropped by Pass A)
            AlignerToken("庚", 25000, 25200),  # cross-beat jump (must be dropped by Pass B via b01 anchor)
            AlignerToken("辛", 25400, 25600),
            AlignerToken("壬", 25600, 25800),
            AlignerToken("癸", 25800, 26000),
            AlignerToken("子", 26000, 26200),
        ]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01", "b02", "b03"],
            spans=spans,
            aligner_tokens=tokens,
            chapter_audio_dur_ms=27000,
            fps=30,
        )
        self.assertEqual(res.forward_jump_demotions, 2)
        self.assertLess(res.beats[1].max_end_ms, 2500)

    def test_span_scoped_pron_no_leak_and_repeated_words(self) -> None:
        beat = compile_beat_text(
            "{{pron:重|chong2|崇}}新看{{pron:重|zhong4|众}}量，不改变后面的重量。",
            chapter_id="ch01",
            beat_id="b01",
            lexicon=self.lexicon,
        )
        fmt_tags = format_beat_for_fish(beat, mode="phoneme_tags")
        self.assertEqual(
            fmt_tags.tts_text,
            "<|phoneme_start|>chong2<|phoneme_end|>新看<|phoneme_start|>zhong4<|phoneme_end|>量，不改变后面的重量。",
        )
        fmt_homo = format_beat_for_fish(beat, mode="homophone_fallback")
        self.assertEqual(fmt_homo.tts_text, "崇新看众量，不改变后面的重量。")

    def test_inline_pron_different_reading_does_not_reuse_wrong_lexicon_fallback(self) -> None:
        beat = compile_beat_text("{{pron:单于|dan1 yu2}}", chapter_id="ch01", beat_id="b01", lexicon=self.lexicon)
        self.assertIsNone(beat.spans[0].pron_override.homophone_fallback)
        with self.assertRaises(ValueError):
            format_beat_for_fish(beat, mode="homophone_fallback", missing_fallback_policy="raise")
        fmt_pass = format_beat_for_fish(beat, mode="homophone_fallback", missing_fallback_policy="passthrough")
        self.assertEqual(fmt_pass.tts_text, "单于")

    def test_malformed_and_empty_tags_and_unicode_u_pinyin(self) -> None:
        ov = PronOverride(target="吕", syllables=("Lü3",), source="inline")
        self.assertEqual(ov.syllables, ("lv3",))
        for bad in (
            "测试{{say:foo}}未闭合",
            "测试{{pron:大宛|da4 yuan1",
            "测试{{say:a|b|c}}",
            "测试{{say:|}}",
            "测试{{pron:大宛|   }}",
            "测试{{{pron:重耳|chong2 er3}}}",
        ):
            with self.assertRaises(ValueError):
                compile_beat_text(bad, chapter_id="ch01", beat_id="b01")

    def test_ascii_longest_merge_and_220ms_slow_gap(self) -> None:
        vocab = {"gpt", "4", "4o", "v2", "v2ray"}
        raw = [
            AlignerToken("g", 0, 100),
            AlignerToken("p", 280, 380),  # 180ms gap (slow letter-by-letter narration)
            AlignerToken("t", 560, 660),  # 180ms gap
            AlignerToken("4", 1000, 1100),
            AlignerToken("o", 1250, 1350),  # 150ms gap
            AlignerToken("v", 2000, 2050),
            AlignerToken("2", 2060, 2100),
            AlignerToken("ray", 2110, 2200),
        ]
        merged = normalize_aligner_tokens(raw, ref_ascii_vocab=vocab)
        self.assertEqual([t.text for t in merged], ["gpt", "4o", "v2ray"])
        self.assertEqual((merged[0].start_ms, merged[0].end_ms), (0, 660))
        self.assertEqual((merged[1].start_ms, merged[1].end_ms), (1000, 1350))
        self.assertEqual((merged[2].start_ms, merged[2].end_ms), (2000, 2200))

    def test_breathing_tail_explicit_separation(self) -> None:
        spans = [SpanAlignInput("b01_s0", "b01", "测试", "测试")]
        tokens = [AlignerToken("测", 0, 500), AlignerToken("试", 500, 1000)]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01"],
            spans=spans,
            aligner_tokens=tokens,
            chapter_audio_dur_ms=1000,
            chapter_visual_min_dur_ms=1400,
            fps=30,
        )
        self.assertEqual(res.breathing_tail_ms, 400)
        self.assertEqual(res.breathing_tail_frames, 12)
        self.assertEqual(res.beats[-1].breathing_tail_ms, 400)
        self.assertEqual(res.beats[-1].breathing_tail_frames, 12)
        self.assertEqual(res.beats[-1].frame_count, 42)

    def test_word_level_ascii_no_single_letter_cross_beat_mismatch(self) -> None:
        spans = [
            SpanAlignInput("b01_s0", "b01", "使用", "使用"),
            SpanAlignInput("b01_s1", "b01", "GPT", "GPT"),
            SpanAlignInput("b02_s0", "b02", "调用", "调用"),
            SpanAlignInput("b02_s1", "b02", "API", "API"),
        ]
        tokens = [
            AlignerToken("使", 0, 200),
            AlignerToken("用", 200, 400),
            AlignerToken("调", 5000, 5200),
            AlignerToken("用", 5200, 5400),
            AlignerToken("A", 5400, 5500),
            AlignerToken("PI", 5500, 5700),
        ]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01", "b02"],
            spans=spans,
            aligner_tokens=tokens,
            chapter_audio_dur_ms=6000,
            fps=30,
        )
        gpt_span = next(s for s in res.aligned_spans if s.span_id == "b01_s1")
        self.assertLess(gpt_span.end_ms, 1500)
        api_span = next(s for s in res.aligned_spans if s.span_id == "b02_s1")
        self.assertEqual(api_span.start_ms, 5400)
        self.assertEqual(api_span.end_ms, 5700)

    def test_lnds_and_positional_cross_beat_outlier_guard(self) -> None:
        spans = [
            SpanAlignInput("b01_s0", "b01", "甲乙丙丁的", "甲乙丙丁的"),
            SpanAlignInput("b02_s0", "b02", "戊己庚辛壬", "戊己庚辛壬"),
        ]
        tokens = [
            AlignerToken("甲", 0, 200),
            AlignerToken("乙", 200, 400),
            AlignerToken("丙", 400, 600),
            AlignerToken("丁", 600, 800),
            AlignerToken("的", 25000, 25180),
            AlignerToken("戊", 25200, 25400),
            AlignerToken("己", 25400, 25600),
            AlignerToken("庚", 25600, 25800),
            AlignerToken("辛", 25800, 26000),
            AlignerToken("壬", 26000, 26200),
        ]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01", "b02"],
            spans=spans,
            aligner_tokens=tokens,
            chapter_audio_dur_ms=27000,
            fps=30,
        )
        self.assertEqual(res.forward_jump_demotions, 1)
        self.assertLess(res.beats[0].max_end_ms, 2000)

    def test_srt_export_non_overlapping_and_clean_lines(self) -> None:
        self.assertEqual(format_srt_timestamp(-50), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(3723456), "01:02:03,456")
        spans = [
            SpanAlignInput("b01_s0", "b01", "第一句\n\n换行", "第一句换行"),
            SpanAlignInput("b02_s0", "b02", "第二句", "第二句"),
        ]
        tokens = [
            AlignerToken("第", 0, 200),
            AlignerToken("一", 200, 400),
            AlignerToken("句", 400, 600),
            AlignerToken("换", 600, 800),
            AlignerToken("行", 800, 1200),
            AlignerToken("第", 1000, 1300),
            AlignerToken("二", 1300, 1600),
            AlignerToken("句", 1600, 1900),
        ]
        res = align_chapter_spans(
            chapter_id="ch01",
            beat_order=["b01", "b02"],
            spans=spans,
            aligner_tokens=tokens,
            chapter_audio_dur_ms=2200,
            fps=30,
        )
        srt = build_beat_srt(res.beats, res.aligned_spans)
        self.assertIn("第一句 换行", srt)
        self.assertIn("00:00:00,000 --> 00:00:01,000", srt)
        self.assertIn("00:00:01,000 --> 00:00:01,900", srt)

    def test_fish_api_url_validation(self) -> None:
        with self.assertRaises(RuntimeError):
            _call_fish_audio_tts("测试", api_key="k", api_base="not-a-url")

    def test_full_s0_1_runner_both_modes_offline_cannot_pass_gate(self) -> None:
        for mode in ("phoneme_tags", "homophone_fallback"):
            report = run_s0_1(mode=mode, fps=30)
            self.assertTrue(report["offline_contract_passed"], f"Failed in mode={mode}: {report['metrics']}")
            self.assertFalse(report["gate_s0_1_passed"])
            self.assertEqual(report["gate_status_note"], "OFFLINE_SYNTHETIC_ONLY_GATE_NOT_PASSED")
            self.assertEqual(report["metrics"]["zero_frame_beats"], 0)
            self.assertEqual(report["metrics"]["breathing_tail_ms"], 400)
            self.assertEqual(report["metrics"]["breathing_tail_frames"], 12)
            self.assertGreaterEqual(report["metrics"]["span_nonempty_coverage"], 0.98)


if __name__ == "__main__":
    unittest.main()
