"""Milestone 1-2 (`backend/stages/s3_storyboard_compiler.py` & `backend/assets/DESIGN.default.md`) contract tests."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from backend.cli.main import main as cli_main
from backend.providers.llm.openai_compat import OpenAICompatClient
from backend.stages.s2_script_compiler import compile_script_markdown
from backend.stages.s3_storyboard_compiler import (
    StoryboardCompileError,
    compile_storyboard_file,
    compile_storyboard_yaml,
    compute_3gram_containment,
    generate_storyboard_draft,
    load_design_spec,
)

SAMPLE_SOURCE_DOC = """# 丝绸之路经济与贸易数据
据《汉书·西域传》记载：“西域以孝武时始通，本三十六国，其后稍分至五十余。”
| 年份 | 贸易额(万元) | 增长率 |
| --- | --- | --- |
| 2022 | 123000 | 12.34% |
| 2024 | 25.6万 | 18.5% |
"""

SAMPLE_SCRIPT_MD = """## Chapter [ch01] 丝路与数据
### Beat [b01]
公元前221年-公元220年之间，张骞出使大宛与龟兹，带来了跨洲贸易格局的深刻变革。
### Beat [b02]
据史书记载，西域以孝武时始通，本三十六国，其后稍分至五十余，规模持续扩大。
### Beat [b03]
根据公开数据统计，该领域近两年实现了跨越式增长，呈现出稳健上升的发展态势。
## Chapter [ch02] 对比与视觉
### Beat [b01]
传统陆路运输成本高且周期长，而现代多式联运显著降低了物流损耗并提升了时效。
### Beat [b02]
请看这张现场拍摄的丝绸之路古驿站航拍图，它直观展示了河西走廊的地形特征。
"""

VALID_STORYBOARD_YAML = """# 顶层手写注释：必须全程保留
theme_id: editorial_light
chapters:
  # 第一章注释：不可丢弃
  - chapter_id: ch01
    beats:
      - beat_id: b01 # b01 行内注释
        primitive_min_dur_ms: 3500
        payload:
          primitive: editorial_card
          title: 丝路开通的意义
          bullets:
            - 打通中原与中亚商道
            - 促进大宛与龟兹文化交汇
      - beat_id: b02
        primitive_min_dur_ms: 3500
        payload:
          primitive: evidence_doc
          source_title: 《汉书·西域传》
          quote_body: 西域以孝武时始通，本三十六国，其后稍分至五十余。
          citation_note: 班固 撰
      - beat_id: b03
        primitive_min_dur_ms: 3500
        payload:
          primitive: data_chart
          chart_type: bar
          title: 贸易额年度对比
          unit_label: 万元
          unit_scale: 10000
          is_illustrative: false
          source_quotes:
            - "| 2022 | 123000 | 12.34% |"
            - "| 2024 | 25.6万 | 18.5% |"
          points:
            - label: "2022年"
              value: 12.3
            - label: "2024年"
              value: 25.6
  - chapter_id: ch02
    beats:
      - beat_id: b01
        primitive_min_dur_ms: 3500
        payload:
          primitive: split_compare
          title: 运输方式演进
          left_heading: 传统陆运
          right_heading: 现代联运
          left_items:
            - 单程耗时较长
            - 沿途损耗偏大
          right_items:
            - 铁路海运无缝衔接
            - 交付周期大幅缩短
      - beat_id: b02
        primitive_min_dur_ms: 3500
        payload:
          primitive: media_stage
          asset_id: silk_road_map
          caption: 河西走廊古驿站示意图
          fit: contain
"""


def _build_script_compiled() -> dict:
    res, _ = compile_script_markdown(SAMPLE_SCRIPT_MD, job_id="m1_2_test")
    return res.artifact


def _mock_llm(responses: list[str]) -> OpenAICompatClient:
    it = iter(responses)

    def _transport(_req, _timeout):
        content = next(it)
        payload = {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 35, "total_tokens": 50},
        }
        return 200, json.dumps(payload).encode("utf-8")

    return OpenAICompatClient(api_key="sk-test-m1-2", transport=_transport)


class TestM12StoryboardCompiler(unittest.TestCase):
    def test_valid_compile_visual_hash_decoupled_from_comments_and_design_default(self) -> None:
        design_text, design_sha = load_design_spec()
        self.assertIn("editorial_light", design_text)
        self.assertEqual(len(design_sha), 64)

        sc = _build_script_compiled()
        manifest = {
            "schema_version": "1.0",
            "job_id": "m1_2_test",
            "assets": [
                {
                    "asset_id": "silk_road_map",
                    "kind": "image",
                    "path": "assets/silk_road_map.png",
                    "license": "cc0",
                }
            ],
        }
        res1, _ = compile_storyboard_yaml(
            VALID_STORYBOARD_YAML,
            script_compiled=sc,
            job_id="m1_2_test",
            source_text=SAMPLE_SOURCE_DOC,
            asset_manifest_data=manifest,
            prod=True,
        )
        self.assertEqual(len(res1.artifact["chapters"]), 2)
        self.assertEqual(res1.artifact["illustrative_chart_ratio"], 0.0)
        self.assertEqual(res1.warnings, [])

        # Modifying YAML comments must NOT change chapter visual_hash
        modified_comment_yaml = VALID_STORYBOARD_YAML.replace("顶层手写注释：必须全程保留", "修改后的注释内容")
        res2, _ = compile_storyboard_yaml(
            modified_comment_yaml,
            script_compiled=sc,
            job_id="m1_2_test",
            source_text=SAMPLE_SOURCE_DOC,
            asset_manifest_data=manifest,
            prod=True,
        )
        self.assertEqual(res1.artifact["chapters"][0]["visual_hash"], res2.artifact["chapters"][0]["visual_hash"])
        self.assertNotEqual(res1.artifact["source_sha256"], res2.artifact["source_sha256"])

    def test_composite_key_binding_missing_and_orphan_beats_fail_fast(self) -> None:
        sc = _build_script_compiled()
        # Drop (ch02, b02) -> missing beat error
        missing_yaml = VALID_STORYBOARD_YAML.split("      - beat_id: b02\n        primitive_min_dur_ms: 3500\n        payload:\n          primitive: media_stage")[0]
        with self.assertRaises(StoryboardCompileError) as ctx:
            compile_storyboard_yaml(missing_yaml, script_compiled=sc, job_id="m1_2_missing", source_text=SAMPLE_SOURCE_DOC)
        self.assertIn("BEAT_BINDING_MISMATCH", str(ctx.exception))
        self.assertIn("ch02", str(ctx.exception))
        self.assertIn("b02", str(ctx.exception))

        # Add orphan (ch02, b03) -> orphan beat error
        orphan_yaml = VALID_STORYBOARD_YAML + """      - beat_id: b03
        primitive_min_dur_ms: 3500
        payload:
          primitive: editorial_card
          title: 孤儿卡片
          bullets:
            - 这是一条孤儿分镜
"""
        with self.assertRaises(StoryboardCompileError) as ctx2:
            compile_storyboard_yaml(orphan_yaml, script_compiled=sc, job_id="m1_2_orphan", source_text=SAMPLE_SOURCE_DOC)
        self.assertIn("orphan=", str(ctx2.exception))
        self.assertIn("b03", str(ctx2.exception))

    def test_data_chart_anti_hallucination_and_illustrative_ratio_warn(self) -> None:
        sc = _build_script_compiled()
        manifest = {
            "schema_version": "1.0",
            "job_id": "m1_2_chart",
            "assets": [{"asset_id": "silk_road_map", "kind": "image", "path": "assets/silk_road_map.png", "license": "cc0"}],
        }

        # 1. Quote not found in source -> blocked
        bad_quote_yaml = VALID_STORYBOARD_YAML.replace("| 2022 | 123000 | 12.34% |", "| 2022 | 999999 | 99% |")
        with self.assertRaises(StoryboardCompileError) as ctx_q:
            compile_storyboard_yaml(bad_quote_yaml, script_compiled=sc, job_id="m1_2_chart", source_text=SAMPLE_SOURCE_DOC, asset_manifest_data=manifest)
        self.assertIn("DATA_CHART_QUOTE_NOT_FOUND", str(ctx_q.exception))

        # 2. Numeric value outside <=1% & 1-dp tolerance -> blocked
        bad_val_yaml = VALID_STORYBOARD_YAML.replace("value: 12.3", "value: 15.0")
        with self.assertRaises(StoryboardCompileError) as ctx_v:
            compile_storyboard_yaml(bad_val_yaml, script_compiled=sc, job_id="m1_2_chart", source_text=SAMPLE_SOURCE_DOC, asset_manifest_data=manifest)
        self.assertIn("DATA_CHART_VALUE_UNGROUNDED", str(ctx_v.exception))

        # 3. total_data_charts >= 2 and > 25% illustrative -> WARN
        two_charts_yaml = VALID_STORYBOARD_YAML.replace(
            """          primitive: editorial_card
          title: 丝路开通的意义
          bullets:
            - 打通中原与中亚商道
            - 促进大宛与龟兹文化交汇""",
            """          primitive: data_chart
          chart_type: line
          title: 示意趋势图
          is_illustrative: true
          points:
            - label: 初期
              value: 10
            - label: 后期
              value: 30""",
        )
        res_warn, _ = compile_storyboard_yaml(
            two_charts_yaml,
            script_compiled=sc,
            job_id="m1_2_chart",
            source_text=SAMPLE_SOURCE_DOC,
            asset_manifest_data=manifest,
        )
        self.assertAlmostEqual(res_warn.artifact["illustrative_chart_ratio"], 0.5)
        self.assertTrue(any("ILLUSTRATIVE_CHART_RATIO_HIGH" in w for w in res_warn.warnings))

    def test_3gram_containment_blocks_copy_paste_and_exempts_evidence_doc(self) -> None:
        sc = _build_script_compiled()
        manifest = {
            "schema_version": "1.0",
            "job_id": "m1_2_dedup",
            "assets": [{"asset_id": "silk_road_map", "kind": "image", "path": "assets/silk_road_map.png", "license": "cc0"}],
        }
        # evidence_doc.quote_body overlaps ~100% with beat b02 spoken and MUST pass (explicitly exempted)
        res_ok, _ = compile_storyboard_yaml(
            VALID_STORYBOARD_YAML,
            script_compiled=sc,
            job_id="m1_2_dedup",
            source_text=SAMPLE_SOURCE_DOC,
            asset_manifest_data=manifest,
        )
        self.assertEqual(len(res_ok.artifact["chapters"]), 2)

        # Copy-pasting beat spoken into editorial_card bullets -> CONTAINMENT_TOO_HIGH (>60%)
        copy_yaml = VALID_STORYBOARD_YAML.replace(
            """            - 打通中原与中亚商道
            - 促进大宛与龟兹文化交汇""",
            """            - 张骞出使大宛与龟兹
            - 带来了跨洲贸易格局的深刻变革""",
        )
        with self.assertRaises(StoryboardCompileError) as ctx_c:
            compile_storyboard_yaml(
                copy_yaml,
                script_compiled=sc,
                job_id="m1_2_dedup",
                source_text=SAMPLE_SOURCE_DOC,
                asset_manifest_data=manifest,
            )
        self.assertIn("CONTAINMENT_TOO_HIGH", str(ctx_c.exception))

        # Proper noun (case/NFKC insensitive) & short inline quote exclusion prevents false positive
        ratio = compute_3gram_containment(
            ["「西域」促进大宛与龟兹文化交汇"],
            "张骞出使西域大宛与龟兹带来了深刻变革",
            proper_nouns=["大宛", "龟兹"],
        )
        self.assertEqual(ratio, 0.0)
        # Full-bullet quote-wrapping evasion is blocked (not stripped when >50% of bullet is quoted)
        ratio_evade = compute_3gram_containment(
            ["「张骞出使大宛与龟兹带来了深刻变革」"],
            "张骞出使大宛与龟兹带来了深刻变革",
        )
        self.assertGreater(ratio_evade, 0.60)
        # Space-padding between 2-char chunks cannot evade 3-gram containment
        ratio_space = compute_3gram_containment(
            ["中国 经济 在今 年上 半年 实现 了超 预期 稳定 增长"],
            "中国经济在今年上半年实现了超预期稳定增长",
        )
        self.assertGreater(ratio_space, 0.90)

    def test_ruamel_comment_preserving_auto_repair_and_transactional_writeback(self) -> None:
        sc = _build_script_compiled()
        manifest = {
            "schema_version": "1.0",
            "job_id": "m1_2_repair",
            "assets": [{"asset_id": "silk_road_map", "kind": "image", "path": "assets/silk_road_map.png", "license": "cc0"}],
        }
        # Break ch01/b01 title length (>14 chars) to trigger Auto-Repair
        broken_yaml = VALID_STORYBOARD_YAML.replace(
            "title: 丝路开通的意义",
            "title: 这是一个远远超过十四个字硬上限的标题内容",
        )
        # Attempt 1 still violates containment; Attempt 2 succeeds cleanly
        repaired_bad_containment = json.dumps(
            {
                "primitive": "editorial_card",
                "title": "丝路开通意义",
                "bullets": ["张骞出使大宛与龟兹", "带来了跨洲贸易格局的深刻变革"],
            },
            ensure_ascii=False,
        )
        repaired_good = json.dumps(
            {
                "primitive": "editorial_card",
                "title": "丝路开通意义",
                "bullets": ["打通东西方商贸走廊", "推动跨区域文明交流"],
            },
            ensure_ascii=False,
        )
        client = _mock_llm([repaired_bad_containment, repaired_good])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sb_path = td_p / "03_storyboard.yaml"
            sc_path = td_p / "02_script_compiled.json"
            src_path = td_p / "01_source.md"
            am_path = td_p / "asset_manifest.json"
            sb_path.write_text(broken_yaml, encoding="utf-8")
            sc_path.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            src_path.write_text(SAMPLE_SOURCE_DOC, encoding="utf-8")
            (td_p / "assets").mkdir(exist_ok=True)
            (td_p / "assets" / "silk_road_map.png").write_bytes(b"fake-png")
            am_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

            res = compile_storyboard_file(
                sb_path,
                script_compiled_path=sc_path,
                source_doc_path=src_path,
                asset_manifest_path=am_path,
                auto_repair=True,
                llm_client=client,
                max_repair_retries=2,
                save_backup=True,
            )
            self.assertEqual(res.repaired_beats, ["ch01/b01"])
            self.assertTrue(sb_path.with_suffix(".yaml.bak").exists())

            updated_yaml = sb_path.read_text(encoding="utf-8")
            # All comments MUST be preserved by ruamel.yaml round-trip write-back
            self.assertIn("# 顶层手写注释：必须全程保留", updated_yaml)
            self.assertIn("# 第一章注释：不可丢弃", updated_yaml)
            self.assertIn("# b01 行内注释", updated_yaml)
            self.assertIn("丝路开通意义", updated_yaml)
            # source_sha256 matches the rewritten file on disk
            from backend.core.storage import sha256_bytes
            self.assertEqual(res.artifact["source_sha256"], sha256_bytes(updated_yaml.encode("utf-8")))

    def test_asset_manifest_unknown_license_preview_warn_vs_prod_block_and_cli(self) -> None:
        sc = _build_script_compiled()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            assets_dir = td_p / "assets"
            assets_dir.mkdir()
            (assets_dir / "silk_road_map.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

            sb_path = td_p / "03_storyboard.yaml"
            sc_path = td_p / "02_script_compiled.json"
            src_path = td_p / "01_source.md"
            sb_path.write_text(VALID_STORYBOARD_YAML, encoding="utf-8")
            sc_path.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            src_path.write_text(SAMPLE_SOURCE_DOC, encoding="utf-8")

            # Preview mode: auto-discovers silk_road_map.png as `unknown`, warns & succeeds
            buf_prev = io.StringIO()
            with redirect_stdout(buf_prev):
                rc_prev = cli_main([
                    "compile-storyboard",
                    str(sb_path),
                    "--source",
                    str(src_path),
                    "--json",
                ])
            self.assertEqual(rc_prev, 0)
            out_prev = json.loads(buf_prev.getvalue())
            self.assertTrue(out_prev["ok"])
            self.assertTrue(any("PREVIEW_UNKNOWN_LICENSE_WARN" in w for w in out_prev["warnings"]))
            self.assertTrue((td_p / "asset_manifest.json").exists())

            # Prod mode: blocks unknown license cleanly with exit code 1
            buf_prod = io.StringIO()
            with redirect_stdout(buf_prod):
                rc_prod = cli_main([
                    "compile-storyboard",
                    str(sb_path),
                    "--source",
                    str(src_path),
                    "--prod",
                ])
            self.assertEqual(rc_prod, 1)
            self.assertIn("PROD_LICENSE_BLOCKED", buf_prod.getvalue())

            # CLI --auto-repair with missing OPENAI_API_KEY catches RuntimeError cleanly (no traceback)
            broken_path = td_p / "broken.yaml"
            broken_path.write_text(
                VALID_STORYBOARD_YAML.replace("title: 丝路开通的意义", "title: 超过十四个字的非法超长标题测试内容"),
                encoding="utf-8",
            )
            buf_err = io.StringIO()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENAI_BASE_URL": "https://api.openai.com/v1"}, clear=False):
                with redirect_stdout(buf_err):
                    rc_err = cli_main([
                        "compile-storyboard",
                        str(broken_path),
                        "--script-compiled",
                        str(sc_path),
                        "--source",
                        str(src_path),
                        "--auto-repair",
                        "--max-cost-usd",
                        "0.05",
                    ])
            self.assertEqual(rc_err, 1)
            self.assertIn("ERROR:", buf_err.getvalue())

    def test_generate_storyboard_draft_strips_code_fence(self) -> None:
        sc = _build_script_compiled()
        client = _mock_llm([f"```yaml\n{VALID_STORYBOARD_YAML}\n```"])
        draft = generate_storyboard_draft(sc, llm_client=client)
        self.assertIn("theme_id: editorial_light", draft)
        self.assertNotIn("```", draft)


    def test_round1_fuzz_regressions_grounding_security_and_yaml(self) -> None:
        from backend.stages.s3_storyboard_compiler import (
            _extract_source_numbers,
            _number_matches_source,
            _resolve_and_validate_asset_manifest,
        )

        # 1. unit_scale never divides (no inflation bypass) & compound Chinese units parsed
        src_nums = _extract_source_numbers(["数值为 123000，投资5百万，预算2十亿，毛利率12.5%"])
        self.assertFalse(_number_matches_source(1230000000.0, src_nums, unit_scale=10000.0))
        self.assertTrue(_number_matches_source(12.3, src_nums, unit_scale=10000.0))
        self.assertTrue(_number_matches_source(5_000_000.0, src_nums))
        self.assertTrue(_number_matches_source(2_000_000_000.0, src_nums))
        self.assertFalse(_number_matches_source(1250.0, src_nums, unit_scale=100.0))
        self.assertFalse(_number_matches_source(0.00125, src_nums, unit_scale=100.0))
        with self.assertRaises(ValueError):
            _number_matches_source(10.0, src_nums, unit_scale=0.0)

        # 2. Asset security: absolute path, symlink escape, duplicate asset_id, non-visual kind blocked
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            assets_dir = td_p / "assets"
            assets_dir.mkdir()
            (assets_dir / "hero.png").write_bytes(b"png")
            secret = td_p / "secret.png"
            secret.write_bytes(b"secret")
            (assets_dir / "escape.png").symlink_to(secret)

            with self.assertRaises(StoryboardCompileError):
                _resolve_and_validate_asset_manifest(
                    job_id="j",
                    referenced_asset_ids=["abs"],
                    asset_manifest_data={
                        "job_id": "j",
                        "assets": [{"asset_id": "abs", "kind": "image", "path": "/etc/passwd", "license": "cc0"}],
                    },
                    assets_dir=assets_dir,
                    prod=True,
                )
            with self.assertRaises(StoryboardCompileError):
                _resolve_and_validate_asset_manifest(
                    job_id="j",
                    referenced_asset_ids=["esc"],
                    asset_manifest_data={
                        "job_id": "j",
                        "assets": [{"asset_id": "esc", "kind": "image", "path": "assets/escape.png", "license": "cc0"}],
                    },
                    assets_dir=assets_dir,
                    prod=True,
                )
            with self.assertRaises(StoryboardCompileError):
                _resolve_and_validate_asset_manifest(
                    job_id="j",
                    referenced_asset_ids=["dup"],
                    asset_manifest_data={
                        "job_id": "j",
                        "assets": [
                            {"asset_id": "dup", "kind": "image", "path": "assets/hero.png", "license": "cc0"},
                            {"asset_id": "dup", "kind": "image", "path": "assets/hero.png", "license": "cc0"},
                        ],
                    },
                    assets_dir=assets_dir,
                    prod=True,
                )
            with self.assertRaises(StoryboardCompileError):
                _resolve_and_validate_asset_manifest(
                    job_id="j",
                    referenced_asset_ids=["bgm1"],
                    asset_manifest_data={
                        "job_id": "j",
                        "assets": [{"asset_id": "bgm1", "kind": "bgm", "path": "assets/hero.png", "license": "cc0"}],
                    },
                    assets_dir=assets_dir,
                    prod=True,
                )

        # 3. Bool chapter_id on beat rejected
        sc = _build_script_compiled()
        bool_yaml = VALID_STORYBOARD_YAML.replace(
            "      - beat_id: b01 # b01 行内注释",
            "      - chapter_id: false\n        beat_id: b01",
        )
        with self.assertRaises(StoryboardCompileError):
            compile_storyboard_yaml(bool_yaml, script_compiled=sc, job_id="bool_ch", source_text=SAMPLE_SOURCE_DOC)


    def test_round2_fuzz_regressions(self) -> None:
        """Regression guard for Round-2 adversarial fuzz findings (BUG-R2-01/02, R2-RT-CRASH-01, S3-CMT-01, nested alias, homoglyph path, null byte)."""
        from backend.stages.s3_storyboard_compiler import (
            _dump_storyboard_yaml_rt,
            _extract_source_numbers,
            _parse_storyboard_yaml_rt,
            _patch_rt_mapping_in_place,
            _resolve_and_validate_asset_manifest,
            normalize_for_quote_match,
            validate_data_chart_grounding,
        )

        # 1. BUG-R2-02: letter-prefixed decimal must not parse fractional tail as 10x number
        nums = _extract_source_numbers(["GDP1.12千亿"])
        self.assertNotIn((1.2e12, False), nums)

        # 2. BUG-R2-01: whitespace-separated bare numeric/symbol quotes rejected
        corpus = normalize_for_quote_match("2025年，公司营收123456元，| 12 | 34 |，增长12 %，占比50%。")
        for bad_q in ("| 12 | 34 |", "12 %", "  12  34  "):
            with self.assertRaises(StoryboardCompileError) as ctx:
                validate_data_chart_grounding(
                    {"primitive": "data_chart", "source_quotes": [bad_q], "points": [{"label": "A", "value": 12.0}]},
                    normalized_corpus=corpus,
                    chapter_id="ch01",
                    beat_id="b01",
                )
            self.assertIn("DATA_CHART_QUOTE_TOO_TRIVIAL", str(ctx.exception))

        # 3. R2-RT-CRASH-01 + S3-CMT-01 + R2-CMT-TYPECHANGE-01: comment rescue without emitter crash
        s1 = (
            "# GLOBAL\n"
            "chapters:\n"
            "  - chapter_id: ch01\n"
            "    beats:\n"
            "      - beat_id: b01\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 标题一\n"
            "          bullets:\n"
            "            - 第一条 # ITEM1_CMT\n"
            "            - 第二条 # ITEM2_CMT\n"
            "            - 第三条 # ITEM3_CMT\n"
            "      # BEAT2_COMMENT\n"
            "      - beat_id: b02\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 标题二\n"
            "          bullets:\n"
            "            - 另一条\n"
        )
        yml, doc = _parse_storyboard_yaml_rt(s1)
        _patch_rt_mapping_in_place(
            doc["chapters"][0]["beats"][0]["payload"],
            {"primitive": "editorial_card", "title": "新标题", "bullets": ["精简条目"]},
        )
        out_shrink = _dump_storyboard_yaml_rt(yml, doc)
        for marker in ("# BEAT2_COMMENT", "# ITEM1_CMT", "# ITEM2_CMT", "# ITEM3_CMT"):
            self.assertIn(marker, out_shrink)

        yml2, doc2 = _parse_storyboard_yaml_rt(s1)
        _patch_rt_mapping_in_place(
            doc2["chapters"][0]["beats"][0]["payload"],
            {
                "primitive": "timeline_cycle",
                "title": "阶段演进",
                "steps": [{"label": "步骤一", "detail": "起步"}, {"label": "步骤二", "detail": "提速"}],
            },
        )
        self.assertIn("# BEAT2_COMMENT", _dump_storyboard_yaml_rt(yml2, doc2))

        yml3, doc3 = _parse_storyboard_yaml_rt("a:\n  x: 1 # X_CMT\n  # SIBLING_CMT\nb: 2\n")
        _patch_rt_mapping_in_place(doc3, {"a": "scalar_now", "b": 2})
        self.assertIn("# SIBLING_CMT", _dump_storyboard_yaml_rt(yml3, doc3))

        # 4. R2-YAML-NESTED-ALIAS-01: nested YAML alias inside payload rejected
        sc_two = {
            "job_id": "j",
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [
                        {"chapter_id": "ch01", "beat_id": "b01", "raw_text": "光伏装机扩容，度电成本下滑。"},
                        {"chapter_id": "ch01", "beat_id": "b02", "raw_text": "储能协同消纳，电网稳定性提升。"},
                    ],
                }
            ],
        }
        nested_alias_yaml = (
            "chapters:\n"
            "  - chapter_id: ch01\n"
            "    beats:\n"
            "      - beat_id: b01\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 标题一\n"
            "          bullets: &shared_bullets [装机扩容, 成本下滑]\n"
            "      - beat_id: b02\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 标题二\n"
            "          bullets: *shared_bullets\n"
        )
        with self.assertRaises(StoryboardCompileError) as ctx_alias:
            compile_storyboard_yaml(nested_alias_yaml, script_compiled=sc_two, job_id="j")
        self.assertIn("anchor/alias", str(ctx_alias.exception).lower())

        # 5. R2-PATH-HOMO + null byte rejection
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td) / "assets"
            adir.mkdir()
            (adir / "real.png").write_bytes(b"png")
            for bad_p in ("assets/\uff0e\uff0e/real.png", "assets/nonexistent_sub/real.png", "assets/real.png\x00.txt"):
                with self.assertRaises(StoryboardCompileError):
                    _resolve_and_validate_asset_manifest(
                        job_id="j",
                        referenced_asset_ids=["u"],
                        asset_manifest_data={
                            "job_id": "j",
                            "assets": [{"asset_id": "u", "kind": "image", "path": bad_p, "license": "cc0"}],
                        },
                        assets_dir=adir,
                        prod=True,
                    )



    def test_external_review_4_fixes(self) -> None:
        """Regression tests for external review 2 P1 + 2 P2 fixes."""
        from backend.core.storage import sha256_bytes
        from backend.stages.s3_storyboard_compiler import load_design_spec

        # 1. [P1] Custom --assets-dir (non-'assets' folder name) round-trip compile twice
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            custom_media = root / "my_media_folder"
            custom_media.mkdir()
            (custom_media / "hero.png").write_bytes(b"fake-png-bytes")
            sc_path = root / "02_script_compiled.json"
            sb_path = root / "03_storyboard.yaml"
            out_path = root / "03_storyboard_compiled.json"
            manifest_path = root / "asset_manifest.json"

            sc_one = {
                "job_id": "j_custom_assets",
                "chapters": [
                    {
                        "chapter_id": "ch01",
                        "beats": [
                            {
                                "chapter_id": "ch01",
                                "beat_id": "b01",
                                "display": "展示自定义素材目录里的英雄配图。",
                                "spoken": "展示自定义素材目录里的英雄配图。",
                            }
                        ],
                    }
                ],
            }
            sc_path.write_text(json.dumps(sc_one, ensure_ascii=False), encoding="utf-8")
            sb_path.write_text(
                "chapters:\n"
                "  - chapter_id: ch01\n"
                "    beats:\n"
                "      - beat_id: b01\n"
                "        payload:\n"
                "          primitive: media_stage\n"
                "          asset_id: hero\n"
                "          caption: 英雄配图\n",
                encoding="utf-8",
            )
            # First compile auto-registers `assets/hero.png` into asset_manifest.json
            res1 = compile_storyboard_file(
                sb_path,
                script_compiled_path=sc_path,
                output_path=out_path,
                job_id="j_custom_assets",
                assets_dir=custom_media,
                asset_manifest_path=manifest_path,
                prod=False,
            )
            self.assertTrue(manifest_path.exists())
            self.assertTrue(any("unknown" in w.lower() for w in res1.warnings))
            # Second compile with identical args must succeed (round-trip)
            res2 = compile_storyboard_file(
                sb_path,
                script_compiled_path=sc_path,
                output_path=out_path,
                job_id="j_custom_assets",
                assets_dir=custom_media,
                asset_manifest_path=manifest_path,
                prod=False,
            )
            self.assertEqual(res1.artifact["chapters"][0]["visual_hash"], res2.artifact["chapters"][0]["visual_hash"])

        # 2. [P1] Packaged backend/assets/DESIGN.default.md + pyproject.toml includes "*.md"
        packaged_design = Path("backend/assets/DESIGN.default.md")
        self.assertTrue(packaged_design.is_file())
        self.assertFalse(Path("templates/DESIGN.default.md").exists())
        text, digest = load_design_spec()
        self.assertEqual(digest, sha256_bytes(packaged_design.read_bytes()))
        self.assertIn("editorial_light", text)
        pyproject_text = Path("pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"*.md"', pyproject_text)

        # 3. [P2] Explicit empty source_text="" must NOT fall back to script text (fail-closed)
        sc_chart = {
            "job_id": "j_empty_src",
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [
                        {
                            "chapter_id": "ch01",
                            "beat_id": "b01",
                            "display": "2025年核心指标同比增长99%。",
                            "spoken": "2025年核心指标同比增长99%。",
                        }
                    ],
                }
            ],
        }
        sb_chart = (
            "chapters:\n"
            "  - chapter_id: ch01\n"
            "    beats:\n"
            "      - beat_id: b01\n"
            "        payload:\n"
            "          primitive: data_chart\n"
            "          chart_type: bar\n"
            "          title: 增速对比\n"
            "          source_quotes:\n"
            "            - 2025年核心指标同比增长99%\n"
            "          points:\n"
            "            - label: '2025'\n"
            "              value: 99.0\n"
            "            - label: 基准\n"
            "              value: 99.0\n"
        )
        with self.assertRaises(StoryboardCompileError) as ctx_empty:
            compile_storyboard_yaml(sb_chart, script_compiled=sc_chart, job_id="j_empty_src", source_text="")
        self.assertIn("DATA_CHART_QUOTE_NOT_FOUND", str(ctx_empty.exception))

        # 4. [P2] Reversed beat order [b02, b01] vs script [b01, b02] fails fast with BEAT_ORDER_MISMATCH
        sc_ord = {
            "job_id": "j_ord",
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [
                        {"chapter_id": "ch01", "beat_id": "b01", "display": "第一条旁白介绍背景。", "spoken": "第一条旁白介绍背景。"},
                        {"chapter_id": "ch01", "beat_id": "b02", "display": "第二条旁白展开分析。", "spoken": "第二条旁白展开分析。"},
                    ],
                }
            ],
        }
        sb_rev = (
            "chapters:\n"
            "  - chapter_id: ch01\n"
            "    beats:\n"
            "      - beat_id: b02\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 核心分析\n"
            "          bullets: [结构拆解]\n"
            "      - beat_id: b01\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 背景概览\n"
            "          bullets: [历史沿革]\n"
        )
        with self.assertRaises(StoryboardCompileError) as ctx_ord:
            compile_storyboard_yaml(sb_rev, script_compiled=sc_ord, job_id="j_ord")
        self.assertIn("BEAT_ORDER_MISMATCH", str(ctx_ord.exception))



    def test_external_review_round2_5_bugs(self) -> None:
        """Regression tests for Round-2 external review 5 bugs."""
        from backend.core.storage import sha256_bytes
        from backend.stages.s3_storyboard_compiler import _extract_source_numbers, _number_matches_source

        # 1. Range hyphen after % / Chinese magnitude unit must extract positive values
        nums = _extract_source_numbers(["该时期价格区间在100-200万元，同比增长3.5%-5.2%，规模100万-200万、10亿-20亿"])
        self.assertTrue(_number_matches_source(5.2, nums))
        self.assertTrue(_number_matches_source(200.0, nums))
        self.assertTrue(_number_matches_source(2000000.0, nums))
        self.assertTrue(_number_matches_source(20e8, nums))
        # Genuine negative still stays negative
        neg_nums = _extract_source_numbers(["同比下降-5.2%，温度-15℃"])
        self.assertTrue(_number_matches_source(-5.2, neg_nums))
        self.assertFalse(_number_matches_source(5.2, neg_nums))
        self.assertTrue(_number_matches_source(-15.0, neg_nums))

        # 2. Ghost asset without assets/ dir AND tampered sha256 must both fail in --prod
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sc_path = root / "02_script_compiled.json"
            sb_path = root / "03_storyboard.yaml"
            am_path = root / "asset_manifest.json"
            sc_one = {
                "job_id": "j_asset_sec",
                "chapters": [
                    {
                        "chapter_id": "ch01",
                        "beats": [{"chapter_id": "ch01", "beat_id": "b01", "display": "配图展示。", "spoken": "配图展示。"}],
                    }
                ],
            }
            sc_path.write_text(json.dumps(sc_one, ensure_ascii=False), encoding="utf-8")
            sb_path.write_text(
                "chapters:\n"
                "  - chapter_id: ch01\n"
                "    beats:\n"
                "      - beat_id: b01\n"
                "        payload:\n"
                "          primitive: media_stage\n"
                "          asset_id: ghost_img\n"
                "          caption: 幽灵图\n",
                encoding="utf-8",
            )
            # 2a. No assets/ directory at all -> must fail with ASSET_FILE_MISSING
            am_path.write_text(
                json.dumps(
                    {
                        "job_id": "j_asset_sec",
                        "assets": [{"asset_id": "ghost_img", "kind": "image", "path": "assets/does_not_exist.png", "license": "cc0"}],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(StoryboardCompileError) as ctx_ghost:
                compile_storyboard_file(sb_path, script_compiled_path=sc_path, prod=True)
            self.assertIn("ASSET_FILE_MISSING", str(ctx_ghost.exception))

            # 2b. Existing file tampered after sha256 recorded -> must fail with ASSET_HASH_MISMATCH
            assets_d = root / "assets"
            assets_d.mkdir()
            real_f = assets_d / "real.png"
            real_f.write_bytes(b"original-bytes")
            orig_sha = sha256_bytes(b"original-bytes")
            real_f.write_bytes(b"tampered-bytes")
            am_path.write_text(
                json.dumps(
                    {
                        "job_id": "j_asset_sec",
                        "assets": [
                            {
                                "asset_id": "ghost_img",
                                "kind": "image",
                                "path": "assets/real.png",
                                "license": "cc0",
                                "sha256": orig_sha,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(StoryboardCompileError) as ctx_sha:
                compile_storyboard_file(sb_path, script_compiled_path=sc_path, prod=True)
            self.assertIn("ASSET_HASH_MISMATCH", str(ctx_sha.exception))

        # 3. 1-dp ROUND_HALF_UP tolerance: 1.25亿 -> 1.3 must pass
        nums_hu = _extract_source_numbers(["当年产值为1.25亿元"])
        self.assertTrue(_number_matches_source(1.3, nums_hu))
        self.assertTrue(_number_matches_source(1.2, nums_hu))

        # 4. theme_id rejects bool (true) and whitespace-only strings
        sc_simple = {
            "job_id": "j_theme",
            "chapters": [
                {
                    "chapter_id": "ch01",
                    "beats": [{"chapter_id": "ch01", "beat_id": "b01", "display": "介绍主题配置。", "spoken": "介绍主题配置。"}],
                }
            ],
        }
        for bad_yaml in (
            "theme_id: '   '\nchapters:\n  - chapter_id: ch01\n    beats:\n      - beat_id: b01\n        payload:\n          primitive: editorial_card\n          title: 标题\n          bullets: [条目]\n",
            "chapters:\n  - chapter_id: ch01\n    theme_id: true\n    beats:\n      - beat_id: b01\n        payload:\n          primitive: editorial_card\n          title: 标题\n          bullets: [条目]\n",
        ):
            with self.assertRaises(StoryboardCompileError) as ctx_th:
                compile_storyboard_yaml(bad_yaml, script_compiled=sc_simple, job_id="j_theme")
            self.assertIn("INVALID_THEME_ID", str(ctx_th.exception))

        # 5. Beat-level outer metadata error (primitive_min_dur_ms: 99999) fails fast with 0 LLM calls
        llm_calls = []

        class _SpyLLM:
            def chat_completion(self, *args, **kwargs):
                llm_calls.append((args, kwargs))
                raise AssertionError("LLM should NOT be called for Beat-level metadata error")

        bad_meta_yaml = (
            "chapters:\n"
            "  - chapter_id: ch01\n"
            "    beats:\n"
            "      - beat_id: b01\n"
            "        primitive_min_dur_ms: 99999\n"
            "        payload:\n"
            "          primitive: editorial_card\n"
            "          title: 标题\n"
            "          bullets: [条目]\n"
        )
        with self.assertRaises(StoryboardCompileError) as ctx_meta:
            compile_storyboard_yaml(
                bad_meta_yaml,
                script_compiled=sc_simple,
                job_id="j_theme",
                auto_repair=True,
                llm_client=_SpyLLM(),  # type: ignore[arg-type]
            )
        self.assertIn("primitive_min_dur_ms", str(ctx_meta.exception))
        self.assertEqual(len(llm_calls), 0)


if __name__ == "__main__":
    unittest.main()
