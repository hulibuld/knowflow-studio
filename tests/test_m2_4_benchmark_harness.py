"""M2-4 unit tests: Fixed 3-domain public corpus Benchmark Harness (KnowFlow vs Naive Baseline)."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.harness import (
    BENCHMARK_CORPORA,
    BenchmarkError,
    render_benchmark_markdown,
    run_benchmark_suite,
)
from benchmarks.run_benchmark import main as bench_cli_main


class TestM24BenchmarkHarness(unittest.TestCase):
    def test_01_full_3_domain_benchmark_knowflow_beats_naive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bench_out"
            report = run_benchmark_suite(output_dir=out_dir)

            self.assertEqual(report["execution_mode"], "offline_deterministic")
            self.assertEqual(len(report["corpora"]), 3)
            self.assertEqual([c["corpus_id"] for c in report["corpora"]], list(BENCHMARK_CORPORA))

            # Style profile 2.8s -> 3.5s clamp verified
            sp = report["style_profile"]
            self.assertEqual(sp["profile_name"], "knowflow_bench_editorial")
            self.assertEqual(sp["estimated_visual_change_s"], 2.8)
            self.assertEqual(sp["effective_visual_change_s"], 3.5)

            # Single-rater limitation explicitly disclosed
            meta = report["human_checklist_meta"]
            self.assertTrue(meta["single_rater_limitation"])
            self.assertEqual(meta["rater_count"], 1)
            self.assertIn("single rater", meta["methodology_note"].lower())

            agg_kf = report["aggregate"]["knowflow_styled"]
            agg_nv = report["aggregate"]["naive_baseline"]
            self.assertEqual(agg_kf["end_to_end_pass_rate_pct"], 100.0)
            self.assertEqual(agg_nv["end_to_end_pass_rate_pct"], 0.0)
            self.assertEqual(agg_kf["total_short_beat_violations"], 0)
            self.assertGreater(agg_nv["total_short_beat_violations"], 0)
            self.assertGreater(agg_kf["fact_fidelity_pct"], agg_nv["fact_fidelity_pct"])
            self.assertEqual(agg_kf["chart_grounding_pass_rate_pct"], 100.0)
            self.assertEqual(agg_nv["chart_grounding_pass_rate_pct"], 0.0)
            self.assertGreater(agg_kf["containment_pass_rate_pct"], agg_nv["containment_pass_rate_pct"])
            self.assertLess(agg_kf["mean_non_exempt_containment_pct"], agg_nv["mean_non_exempt_containment_pct"])
            self.assertGreater(agg_kf["human_checklist_mean_5pt"], agg_nv["human_checklist_mean_5pt"])

            # Verify evidence_doc exemption in 03_social_science_lit
            soc = [c for c in report["corpora"] if c["corpus_id"] == "03_social_science_lit"][0]
            self.assertEqual(soc["arms"]["knowflow_styled"]["containment"]["exempt_evidence_doc_count"], 1)

            # Verify files written atomically and Markdown discloses single-rater limitation
            json_p = out_dir / "benchmark_report.json"
            md_p = out_dir / "benchmark_report.md"
            self.assertTrue(json_p.is_file())
            self.assertTrue(md_p.is_file())
            md_text = md_p.read_text(encoding="utf-8")
            self.assertIn("single_rater_limitation=True", md_text)
            self.assertIn("Single-Rater Limitation", md_text)
            self.assertIn("offline_deterministic", md_text)

    def test_02_single_corpus_filter_and_na_chart_grounding(self) -> None:
        report = run_benchmark_suite(corpus_ids=["02_history_timeline"])
        self.assertEqual(len(report["corpora"]), 1)
        self.assertIsNone(report["aggregate"]["knowflow_styled"]["chart_grounding_pass_rate_pct"])
        md_text = render_benchmark_markdown(report)
        self.assertIn("| N/A |", md_text)

    def test_03_fail_fast_validation_symlinks_collisions_and_bad_checklist(self) -> None:
        # Unknown corpus_id
        with self.assertRaises(BenchmarkError) as ctx_u:
            run_benchmark_suite(corpus_ids=["99_nonexistent"])
        self.assertEqual(ctx_u.exception.code, "BENCHMARK_UNKNOWN_CORPUS")

        # Empty corpus_ids
        with self.assertRaises(BenchmarkError) as ctx_e:
            run_benchmark_suite(corpus_ids=[])
        self.assertEqual(ctx_e.exception.code, "BENCHMARK_INVALID_ARGUMENT")

        # Invalid lock_timeout (bool / negative / nan)
        for bad_to in (True, 0, -1, float("nan"), 9999):
            with self.assertRaises(BenchmarkError) as ctx_to:
                run_benchmark_suite(lock_timeout=bad_to)  # type: ignore[arg-type]
            self.assertEqual(ctx_to.exception.code, "BENCHMARK_INVALID_ARGUMENT")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Output dir collision (output_dir is existing file)
            file_as_dir = root / "not_a_dir"
            file_as_dir.write_text("x", encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_fd:
                run_benchmark_suite(output_dir=file_as_dir)
            self.assertEqual(ctx_fd.exception.code, "BENCHMARK_INVALID_OUTPUT_PATH")

            # Output file collision (benchmark_report.json is a directory)
            col_dir = root / "col_out"
            (col_dir / "benchmark_report.json").mkdir(parents=True)
            with self.assertRaises(BenchmarkError) as ctx_col:
                run_benchmark_suite(output_dir=col_dir)
            self.assertEqual(ctx_col.exception.code, "BENCHMARK_INVALID_OUTPUT_PATH")
            self.assertFalse((col_dir / "benchmark_report.md").exists())

            # Symlink output_dir rejected
            real_out = root / "real_out"
            real_out.mkdir()
            sym_out = root / "sym_out"
            sym_out.symlink_to(real_out)
            with self.assertRaises(BenchmarkError) as ctx_sym:
                run_benchmark_suite(output_dir=sym_out)
            self.assertEqual(ctx_sym.exception.code, "REF_SYMLINK_FORBIDDEN")

            # Malformed human_checklist.json (bool score / out of range)
            b_copy = root / "bench_copy"
            shutil.copytree(Path("benchmarks"), b_copy)
            chk_path = b_copy / "human_checklist.json"
            chk = json.loads(chk_path.read_text(encoding="utf-8"))
            chk["ratings"]["01_economics_data"]["knowflow_styled"]["factual_accuracy"] = True
            chk_path.write_text(json.dumps(chk), encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_chk:
                run_benchmark_suite(benchmarks_dir=b_copy)
            self.assertEqual(ctx_chk.exception.code, "BENCHMARK_INVALID_CHECKLIST")

    def test_04_cli_json_contract_and_checked_in_demo_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "cli_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = bench_cli_main(["--output-dir", str(out_dir), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["aggregate"]["knowflow_styled"]["end_to_end_pass_rate_pct"], 100.0)

            # Error path returns structured JSON (no traceback)
            err_buf = io.StringIO()
            with redirect_stdout(err_buf):
                rc_err = bench_cli_main(["--corpus", "invalid_id", "--json"])
            self.assertEqual(rc_err, 1)
            err_payload = json.loads(err_buf.getvalue())
            self.assertFalse(err_payload["ok"])
            self.assertEqual(err_payload["error_code"], "BENCHMARK_UNKNOWN_CORPUS")

        # Verify checked-in demo run artifacts exist and are valid
        demo_json = Path("examples/demo_runs/benchmark_v1/benchmark_report.json")
        demo_md = Path("examples/demo_runs/benchmark_v1/benchmark_report.md")
        self.assertTrue(demo_json.is_file())
        self.assertTrue(demo_md.is_file())
        loaded = json.loads(demo_json.read_text(encoding="utf-8"))
        self.assertTrue(loaded["human_checklist_meta"]["single_rater_limitation"])


    def test_05_round1_adversarial_regressions(self) -> None:
        from benchmarks.harness import (
            _evaluate_fact_fidelity,
            _extract_containment_items,
            _token_matches_text,
        )

        # 1. Boundary & negation-aware fact fidelity (no substring/negation FP)
        self.assertFalse(_token_matches_text("14", "2023年装机1419GW"))
        self.assertFalse(_token_matches_text("20%", "下降了120%"))
        self.assertFalse(_token_matches_text("1419", "装机并不是1419吉瓦"))
        self.assertTrue(_token_matches_text("1419", "2023年累计装机1419吉瓦"))
        self.assertTrue(_token_matches_text("20%", "价格下降约20%"))

        # 2. No token stuffing in non-rendered keys or source_quotes
        gt = {"facts": [{"id": "f1", "category": "numeric", "expected_tokens": ["1419"]}]}
        stuffed_sb = {
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [
                        {
                            "beat_id": "b01",
                            "payload": {
                                "primitive": "data_chart",
                                "title": "假图表",
                                "source_quotes": ["1419"],
                                "hidden_secret": "1419",
                                "data": [{"label": "A", "value": 100}],
                            },
                        }
                    ],
                }
            ]
        }
        fid = _evaluate_fact_fidelity(
            ground_truth=gt,
            script_md="## Chapter [ch01]\n\n### Beat [b01]\n没有真实数据。",
            sb_plain=stuffed_sb,
            source_md="1419",
        )
        self.assertEqual(fid["verified_facts"], 0)

        # 3. Malformed / field-smuggling evidence_doc cannot claim exemption
        items_mal, ex_mal, eval_mal = _extract_containment_items({"primitive": "evidence_doc", "quote_body": None})
        self.assertFalse(ex_mal)
        self.assertTrue(eval_mal)
        _, ex_smug, eval_smug = _extract_containment_items(
            {"primitive": "evidence_doc", "quote_body": "valid", "bullets": ["smuggled"]}
        )
        self.assertFalse(ex_smug)
        self.assertTrue(eval_smug)
        _, ex_ok, eval_ok = _extract_containment_items({"primitive": "evidence_doc", "quote_body": "valid quote"})
        self.assertTrue(ex_ok)
        self.assertFalse(eval_ok)

        # 4. Layout diversity genuinely differentiates KnowFlow (100%) vs Naive (0%) on >=4 beats
        rep = run_benchmark_suite()
        self.assertEqual(rep["aggregate"]["knowflow_styled"]["layout_diversity_pass_rate_pct"], 100.0)
        self.assertEqual(rep["aggregate"]["naive_baseline"]["layout_diversity_pass_rate_pct"], 0.0)
        self.assertEqual(rep["aggregate"]["naive_baseline"]["containment_pass_rate_pct"], 0.0)

        # 5. Markdown table escaping & negative delta (no `+-`)
        rep_mut = json.loads(json.dumps(rep))
        rep_mut["corpora"][0]["domain"] = "Evil | Col\nInjected"
        rep_mut["aggregate"]["knowflow_styled"]["end_to_end_pass_rate_pct"] = 0.0
        rep_mut["aggregate"]["naive_baseline"]["end_to_end_pass_rate_pct"] = 100.0
        md = render_benchmark_markdown(rep_mut)
        self.assertIn("Evil \\| Col Injected", md)
        self.assertNotIn("+-", md)
        self.assertIn("-100.0 pp", md)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_copy = root / "bench_copy"
            shutil.copytree(Path("benchmarks"), b_copy)

            # 6. Symlinked YAML inside style_profile_dir rejected
            real_vr = root / "real_vr.yaml"
            real_vr.write_text((b_copy / "style_profile" / "visual_rhythm.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            (b_copy / "style_profile" / "visual_rhythm.yaml").unlink()
            (b_copy / "style_profile" / "visual_rhythm.yaml").symlink_to(real_vr)
            with self.assertRaises(BenchmarkError) as ctx_sv:
                run_benchmark_suite(benchmarks_dir=b_copy)
            self.assertEqual(ctx_sv.exception.code, "REF_SYMLINK_FORBIDDEN")
            (b_copy / "style_profile" / "visual_rhythm.yaml").unlink()
            shutil.copy2(real_vr, b_copy / "style_profile" / "visual_rhythm.yaml")

            # 7. rater_count=1 with single_rater_limitation=False rejected
            chk_p = b_copy / "human_checklist.json"
            orig_chk = chk_p.read_text(encoding="utf-8")
            bad_chk = json.loads(orig_chk)
            bad_chk["single_rater_limitation"] = False
            chk_p.write_text(json.dumps(bad_chk), encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_sr:
                run_benchmark_suite(benchmarks_dir=b_copy)
            self.assertEqual(ctx_sr.exception.code, "BENCHMARK_INVALID_CHECKLIST")

            # 8. Extra unknown corpus & dimension keys rejected
            bad_chk2 = json.loads(orig_chk)
            bad_chk2["ratings"]["99_unknown"] = {}
            chk_p.write_text(json.dumps(bad_chk2), encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_ec:
                run_benchmark_suite(benchmarks_dir=b_copy)
            self.assertEqual(ctx_ec.exception.code, "BENCHMARK_INVALID_CHECKLIST")
            chk_p.write_text(orig_chk, encoding="utf-8")

            # 9. Malformed / non-dict / invalid chapters storyboard YAML raises BenchmarkError
            sb_p = b_copy / "cases" / "01_economics_data" / "naive_storyboard.yaml"
            sb_p.write_text("- not_a_dict\n", encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_sb1:
                run_benchmark_suite(benchmarks_dir=b_copy, corpus_ids=["01_economics_data"])
            self.assertEqual(ctx_sb1.exception.code, "BENCHMARK_INVALID_STORYBOARD")

            sb_p.write_text("chapters: not_a_list\n", encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_sb2:
                run_benchmark_suite(benchmarks_dir=b_copy, corpus_ids=["01_economics_data"])
            self.assertEqual(ctx_sb2.exception.code, "BENCHMARK_INVALID_STORYBOARD")

    def test_06_round2_adversarial_regressions(self) -> None:
        from benchmarks.harness import (
            MAX_BENCHMARK_FILE_BYTES,
            _evaluate_containment_and_layout,
            _md_escape_cell,
            _token_matches_text,
        )

        # 1. Trailing English sentence period after digits MUST match, while decimals stay anchored
        self.assertTrue(_token_matches_text("1973", "It was not 2000; it was 1973."))
        self.assertTrue(_token_matches_text("1419", "Total capacity reached 1419."))
        self.assertTrue(_token_matches_text("0.417", "The LCOE in 2010 was 0.417."))
        self.assertFalse(_token_matches_text("0.417", "The LCOE in 2010 was 0.4175."))
        self.assertFalse(_token_matches_text("14", "Value is 14.5."))

        # 2. English contractions/cannot and distant same-clause Chinese negation blocked
        self.assertFalse(_token_matches_text("1419", "It wasn't 1419 GW."))
        self.assertFalse(_token_matches_text("20%", "We didn't see 20%."))
        self.assertFalse(_token_matches_text("89%", "It cannot be 89%."))
        self.assertFalse(_token_matches_text("0.417", "这并不是国际可再生能源署所发布的官方统计数字0.417"))
        # Cross-clause negation does NOT suppress next clause
        self.assertTrue(_token_matches_text("0.417", "这并不是2023年的数字，而是2010年的0.417美元"))

        # 3. Malformed/field-smuggling evidence_doc with nested dict + innocent source_title fails containment
        sb_smug = {
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [
                        {
                            "beat_id": "b01",
                            "payload": {
                                "primitive": "evidence_doc",
                                "source_title": "Innocent",
                                "quote_body": "Valid quote",
                                "smuggled": {"nested": "data"},
                            },
                        }
                    ],
                }
            ]
        }
        res_smug = _evaluate_containment_and_layout(
            script_md="## Chapter [ch01]\n\n### Beat [b01]\n这是一段足够长的测试口播文本用来测试豁免边界。",
            sb_plain=sb_smug,
        )
        self.assertEqual(res_smug["exempt_evidence_doc_count"], 0)
        self.assertEqual(res_smug["containment_pass_rate_pct"], 0.0)

        # 4. Backticks escaped in Markdown cells/code spans
        self.assertNotIn("`", _md_escape_cell("evil` [link](https://example.com) `"))

        # 5. Oversized style_profile YAML (>5 MiB) rejected
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_copy = root / "bench_copy"
            shutil.copytree(Path("benchmarks"), b_copy)
            big_yaml = b_copy / "style_profile" / "writing_style.yaml"
            big_yaml.write_text("# " + ("x" * (MAX_BENCHMARK_FILE_BYTES + 10)), encoding="utf-8")
            with self.assertRaises(BenchmarkError) as ctx_big:
                run_benchmark_suite(benchmarks_dir=b_copy)
            self.assertEqual(ctx_big.exception.code, "BENCHMARK_FILE_TOO_LARGE")

    def test_07_external_review_cps_alignment_and_fixture_disclaimer(self) -> None:
        # 1. High-CPS style profile (7.0 chars/s): 22-char beat is 3143ms < 3500ms -> BOTH Stage-2 fails AND short_beat_violations == 1
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b_copy = root / "bench_copy"
            shutil.copytree(Path("benchmarks"), b_copy)
            ws_p = b_copy / "style_profile" / "writing_style.yaml"
            ws_txt = ws_p.read_text(encoding="utf-8")
            if "target_chars_per_sec:" in ws_txt:
                import re as _re
                ws_txt = _re.sub(r"target_chars_per_sec:\s*[0-9.]+", "target_chars_per_sec: 7.0", ws_txt)
            else:
                ws_txt = ws_txt.rstrip() + "\ntarget_chars_per_sec: 7.0\n"
            ws_p.write_text(ws_txt, encoding="utf-8")

            # Replace b01 in knowflow_script.md with exactly 22 spoken Chinese chars (4583ms @4.8cps, 3143ms @7.0cps)
            kf_script_p = b_copy / "cases" / "01_economics_data" / "knowflow_script.md"
            orig_script = kf_script_p.read_text(encoding="utf-8")
            lines = orig_script.splitlines()
            for idx, ln in enumerate(lines):
                if ln.strip() == "### Beat [b01]":
                    lines[idx + 1] = "十三年间全球太阳能光伏成本大幅下降达八成九。"  # 22 chars (21 spoken chars = 3000ms @7.0cps, 4375ms @4.8cps)
                    break
            kf_script_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rep = run_benchmark_suite(benchmarks_dir=b_copy, corpus_ids=["01_economics_data"])
            eng = rep["corpora"][0]["arms"]["knowflow_styled"]["engineering"]
            self.assertFalse(eng["stage2_compile_pass"])
            self.assertIn("BEAT_TOO_SHORT", eng["stage2_errors"][0])
            self.assertEqual(eng["short_beat_violations"], 1)

        # 2. Markdown report explicitly discloses static offline fixture scope for benchmark_v1
        demo_md = Path("examples/demo_runs/benchmark_v1/benchmark_report.md").read_text(encoding="utf-8")
        self.assertIn("Static Offline Fixtures", demo_md)
        self.assertIn("paired live LLM generations", demo_md)

if __name__ == "__main__":
    unittest.main()
