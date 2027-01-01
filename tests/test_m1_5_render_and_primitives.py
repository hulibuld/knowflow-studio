"""Unit & integration tests for M1-5: 5+1 primitives, render kernel, check_frames QA, Auto-Repair & CLI."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from backend.cli.main import main as cli_main
from backend.core.storage import canonical_json_hash
from backend.render import (
    BeatRenderPlan,
    ChapterRenderBackendResult,
    RenderError,
    RenderLayoutError,
    StubDevRenderBackend,
    boxes_intersect,
    compute_safe_zone_box,
    compute_scaled_ai_badge_box,
    compute_scaled_canvas,
    evaluate_frame_layout,
)
from backend.schemas.render import FrameLayoutCheckSchema, LayoutBoxSchema, RenderManifestArtifact
from backend.schemas.storyboard import (
    BeatStoryboardSchema,
    ChapterStoryboardSchema,
    DataChartPayload,
    DataSeriesPoint,
    EditorialCardPayload,
    EvidenceDocPayload,
    MediaStagePayload,
    PrimitiveType,
    SplitComparePayload,
    StoryboardCompiledArtifact,
    TimelineCyclePayload,
    TimelineNode,
)
from backend.schemas.subtitle_style import SubtitleStyleConfig
from backend.schemas.timeline import (
    AlignedSpanSchema,
    BeatTimelineSlotSchema,
    ChapterTimelineSchema,
    SmartSubCueSchema,
    TimelineCompiledArtifact,
)
from backend.stages.s6_render import (
    RenderStageError,
    compile_render_file,
    compile_render_stage,
)
from backend.templates import get_primitive_check_frames, render_beat_scene_html


# Minimal valid 1x1 PNG bytes
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_six_primitive_project(root: Path, *, degraded_ch02: bool = False) -> Tuple[Path, Path]:
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "diagram.png").write_bytes(_TINY_PNG)
    (root / "asset_manifest.json").write_text(
        json.dumps(
            {
                "assets": [
                    {"asset_id": "diagram.png", "path": "assets/diagram.png", "license": "CC0-1.0"}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ch01_beats = [
        BeatStoryboardSchema(
            chapter_id="ch01",
            beat_id="b01",
            payload=EditorialCardPayload(
                title="核心结论",
                subtitle="副标题说明",
                bullets=["第一条要点", "第二条要点"],
            ),
        ),
        BeatStoryboardSchema(
            chapter_id="ch01",
            beat_id="b02",
            payload=TimelineCyclePayload(
                title="历史演进",
                nodes=[
                    TimelineNode(label="1990", title="起步阶段"),
                    TimelineNode(label="2010", title="加速突破", detail="关键里程碑"),
                    TimelineNode(label="2025", title="全面普及"),
                ],
            ),
        ),
        BeatStoryboardSchema(
            chapter_id="ch01",
            beat_id="b03",
            payload=SplitComparePayload(
                title="方案对比",
                left_heading="传统方案",
                right_heading="新架构",
                left_items=["手工拼接", "漂移大"],
                right_items=["确定性帧驱动", "零漂移"],
            ),
        ),
    ]
    ch02_beats = [
        BeatStoryboardSchema(
            chapter_id="ch02",
            beat_id="b01",
            payload=DataChartPayload(
                chart_type="bar",
                title="增长示意",
                unit_label="亿元",
                is_illustrative=True,
                points=[
                    DataSeriesPoint(label="2023", value=12.5),
                    DataSeriesPoint(label="2024", value=25.0),
                    DataSeriesPoint(label="2025", value=41.2),
                ],
            ),
        ),
        BeatStoryboardSchema(
            chapter_id="ch02",
            beat_id="b02",
            payload=EvidenceDocPayload(
                source_title="史记·大宛列传",
                quote_body="大宛在匈奴西南，在汉正西，去汉可万里。",
                citation_note="卷一百二十三",
            ),
        ),
        BeatStoryboardSchema(
            chapter_id="ch02",
            beat_id="b03",
            payload=MediaStagePayload(
                asset_id="diagram.png",
                caption="结构示意图",
                fit="contain",
            ),
        ),
    ]

    sb = StoryboardCompiledArtifact(
        job_id="job_m1_5_test",
        source_sha256="a" * 64,
        chapters=[
            ChapterStoryboardSchema(
                chapter_id="ch01",
                visual_hash=canonical_json_hash({"ch": "ch01"}),
                theme_id="editorial_light",
                beats=ch01_beats,
            ),
            ChapterStoryboardSchema(
                chapter_id="ch02",
                visual_hash=canonical_json_hash({"ch": "ch02"}),
                theme_id="editorial_dark",
                beats=ch02_beats,
            ),
        ],
    )

    def _tl_ch(ch_id: str, degraded: bool = False) -> ChapterTimelineSchema:
        return ChapterTimelineSchema(
            chapter_id=ch_id,
            fps=30,
            chapter_audio_dur_ms=3000,
            chapter_slot_dur_ms=3000,
            breathing_tail_ms=0,
            breathing_tail_frames=0,
            lcs_match_ratio=0.70 if degraded else 0.99,
            interpolated_ratio=0.25 if degraded else 0.01,
            alignment_degraded=degraded,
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
                    max_subtitle_lines=1,
                ),
                BeatTimelineSlotSchema(
                    beat_id="b02",
                    min_start_ms=1000,
                    max_end_ms=2000,
                    slot_start_ms=1000,
                    slot_end_ms=2000,
                    slot_dur_ms=1000,
                    start_frame=30,
                    end_frame=60,
                    frame_count=30,
                    max_subtitle_lines=2,
                ),
                BeatTimelineSlotSchema(
                    beat_id="b03",
                    min_start_ms=2000,
                    max_end_ms=3000,
                    slot_start_ms=2000,
                    slot_end_ms=3000,
                    slot_dur_ms=1000,
                    start_frame=60,
                    end_frame=90,
                    frame_count=30,
                    max_subtitle_lines=1,
                ),
            ],
            aligned_spans=[
                AlignedSpanSchema(
                    span_id="s1",
                    beat_id="b01",
                    display_text="测试一",
                    align_ref_text="测试一",
                    start_ms=0,
                    end_ms=1000,
                    token_count=3,
                    interpolated_token_count=0,
                )
            ],
            subtitles=[
                SmartSubCueSchema(
                    cue_index=1, beat_id="b01", start_ms=0, end_ms=1000, lines=["测试一"]
                )
            ],
        )

    tl = TimelineCompiledArtifact(
        job_id="job_m1_5_test",
        fps=30,
        chapters=[_tl_ch("ch01"), _tl_ch("ch02", degraded=degraded_ch02)],
    )

    sb_path = root / "03_storyboard_compiled.json"
    tl_path = root / "05_timeline_compiled.json"
    sb_path.write_text(json.dumps(sb.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    tl_path.write_text(json.dumps(tl.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    return sb_path, tl_path


class TestM15RenderAndPrimitives(unittest.TestCase):
    def test_01_all_six_primitives_html_escaping_and_illustrative_badge(self) -> None:
        style = SubtitleStyleConfig()
        badge_box = compute_scaled_ai_badge_box(style, 1.0)
        xss_card = EditorialCardPayload(
            title="<img src=x>",
            bullets=["<b>inj</b> & \"q\""],
        )
        html_doc = render_beat_scene_html(
            xss_card,
            ai_label_enabled=True,
            ai_badge_box_px=badge_box,
        )
        self.assertNotIn("<img src=x>", html_doc)
        self.assertIn("&lt;img src=x&gt;", html_doc)
        self.assertIn("data-ai-badge=\"1\"", html_doc)
        self.assertIn("window.__knowflowSetFrame", html_doc)

        # Illustrative data_chart automatically renders 示意图 badge
        chart_ill = DataChartPayload(
            chart_type="line",
            title="趋势示意",
            is_illustrative=True,
            points=[DataSeriesPoint(label="A", value=1), DataSeriesPoint(label="B", value=2)],
        )
        chart_html = render_beat_scene_html(chart_ill, ai_badge_box_px=badge_box)
        self.assertIn('data-illustrative-badge="1">示意图</span>', chart_html)

        # Non-illustrative data_chart does NOT render 示意图 badge
        chart_real = DataChartPayload(
            chart_type="area",
            title="真实数据",
            is_illustrative=False,
            source_quotes=["2024年达到10亿元，2025年达到20亿元"],
            points=[DataSeriesPoint(label="2024", value=10), DataSeriesPoint(label="2025", value=20)],
        )
        chart_real_html = render_beat_scene_html(chart_real, ai_badge_box_px=badge_box)
        self.assertNotIn("data-illustrative-badge", chart_real_html)

        # All 6 primitives have monotonic bounded check_frames
        for ptype in PrimitiveType:
            cfs = get_primitive_check_frames(ptype, 90)
            self.assertGreaterEqual(len(cfs), 3)
            self.assertEqual(cfs[0], 0)
            self.assertEqual(cfs[-1], 89)
            self.assertEqual(cfs, sorted(set(cfs)))
            self.assertEqual(get_primitive_check_frames(ptype, 1), [0])
            self.assertEqual(get_primitive_check_frames(ptype, 0), [])

    def test_02_safe_zone_and_ai_badge_collision_math(self) -> None:
        style = SubtitleStyleConfig()
        w1, h1 = compute_scaled_canvas(style, 1.0)
        self.assertEqual((w1, h1), (1920, 1080))
        w05, h05 = compute_scaled_canvas(style, 0.5)
        self.assertEqual((w05, h05), (960, 540))

        for bad_scale in (0.0, -1.0, 2.5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_scaled_canvas(style, bad_scale)  # type: ignore[arg-type]

        safe_box = compute_safe_zone_box(canvas_width=1920, canvas_height=1080, safe_zone_bottom_px=220)
        ai_raw = compute_scaled_ai_badge_box(style, 1.0)
        ai_box = LayoutBoxSchema(
            x=float(ai_raw["x"]),
            y=float(ai_raw["y"]),
            width=float(ai_raw["width"]),
            height=float(ai_raw["height"]),
        )
        # Clean centered card passes
        ok_chk = evaluate_frame_layout(
            frame_index=0,
            canvas_width=1920,
            canvas_height=1080,
            safe_zone_box=safe_box,
            ai_badge_box=ai_box,
            content_boxes=[LayoutBoxSchema(x=120, y=92, width=1680, height=740)],
        )
        self.assertTrue(ok_chk.ok)

        # Card colliding with bottom safe zone fails
        sz_chk = evaluate_frame_layout(
            frame_index=10,
            canvas_width=1920,
            canvas_height=1080,
            safe_zone_box=safe_box,
            ai_badge_box=ai_box,
            content_boxes=[LayoutBoxSchema(x=120, y=100, width=1680, height=820)],
        )
        self.assertFalse(sz_chk.ok)
        self.assertTrue(sz_chk.safe_zone_collision)

        # Card colliding with AI badge fails
        badge_chk = evaluate_frame_layout(
            frame_index=20,
            canvas_width=1920,
            canvas_height=1080,
            safe_zone_box=safe_box,
            ai_badge_box=ai_box,
            content_boxes=[LayoutBoxSchema(x=120, y=20, width=1780, height=600)],
        )
        self.assertFalse(badge_chk.ok)
        self.assertTrue(badge_chk.ai_badge_collision)
        self.assertTrue(boxes_intersect(ai_box, LayoutBoxSchema(x=120, y=20, width=1780, height=600)))

    def test_03_end_to_end_render_all_6_primitives_and_540p_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            manifest = compile_render_file(
                sb_path,
                timeline_compiled_path=tl_path,
                backend_name="stub_dev",
                scale=0.5,
            )
            self.assertEqual((manifest.width, manifest.height), (960, 540))
            self.assertTrue(manifest.ai_label_enabled)
            self.assertEqual(len(manifest.chapters), 2)
            self.assertTrue((proj / "06_render_manifest.json").is_file())
            self.assertTrue((proj / "renders" / "ch01.mp4").is_file())
            self.assertTrue((proj / "renders" / "ch02.mp4").is_file())
            self.assertTrue((proj / "renders" / "scenes" / "ch02_b01.html").is_file())
            # Verify illustrative badge flag on ch02/b01
            ch02_b01 = manifest.chapters[1].beats[0]
            self.assertTrue(ch02_b01.illustrative_badge_rendered)
            # Verify media_stage HTML embedded data URI (no raw filesystem path)
            media_html = (proj / "renders" / "scenes" / "ch02_b03.html").read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", media_html)
            # Round-trip Pydantic schema validation
            RenderManifestArtifact.model_validate(
                json.loads((proj / "06_render_manifest.json").read_text(encoding="utf-8"))
            )

    def test_04_prod_gates_and_zero_side_effect_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)

            # 1) --prod blocks stub_dev with zero side effects
            with self.assertRaises(RenderError) as ctx:
                compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_name="stub_dev", prod=True)
            self.assertEqual(ctx.exception.code, "STUB_RENDERER_FORBIDDEN_IN_PROD")
            self.assertFalse((proj / "renders").exists())

            # 2) --prod blocks ai_label_enabled=False with zero side effects
            class _FakeProdBackend:
                name = "playwright-cdp"
                def render_chapter(self, **kwargs):
                    raise AssertionError("must not be called")

            with self.assertRaises(RenderStageError) as ctx2:
                compile_render_file(
                    sb_path,
                    timeline_compiled_path=tl_path,
                    ai_label_enabled=False,
                    prod=True,
                    backend_override=_FakeProdBackend(),
                )
            self.assertEqual(ctx2.exception.code, "AI_LABEL_REQUIRED_IN_PROD")
            self.assertFalse((proj / "renders").exists())

            # 3) --prod blocks unknown license on media_stage
            (proj / "asset_manifest.json").write_text(
                json.dumps({"assets": [{"asset_id": "diagram.png", "path": "assets/diagram.png", "license": "unknown"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(RenderStageError) as ctx3:
                compile_render_file(
                    sb_path,
                    timeline_compiled_path=tl_path,
                    prod=True,
                    backend_override=_FakeProdBackend(),
                )
            self.assertEqual(ctx3.exception.code, "RENDER_MEDIA_LICENSE_BLOCKED")
            self.assertFalse((proj / "renders").exists())

        # 4) alignment_degraded blocks render unless allow_degraded=True
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj, degraded_ch02=True)
            with self.assertRaises(RenderStageError) as ctx4:
                compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_name="stub_dev")
            self.assertEqual(ctx4.exception.code, "RENDER_ALIGNMENT_DEGRADED_BLOCKED")
            self.assertFalse((proj / "renders").exists())
            # Passing allow_degraded=True succeeds
            res = compile_render_file(
                sb_path, timeline_compiled_path=tl_path, backend_name="stub_dev", allow_degraded=True
            )
            self.assertEqual(len(res.chapters), 2)

    def test_05_symlink_and_media_traversal_escapes_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            secret = Path(outside) / "secret.png"
            secret.write_bytes(_TINY_PNG)

            # Symlinked media asset blocked
            (proj / "assets" / "diagram.png").unlink()
            os.symlink(secret, proj / "assets" / "diagram.png")
            with self.assertRaises(RenderStageError) as ctx:
                compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_name="stub_dev")
            self.assertEqual(ctx.exception.code, "RENDER_MEDIA_SYMLINK_ESCAPE")
            self.assertFalse((proj / "renders").exists())

            # Restore real media, symlink renders/ dir -> blocked
            (proj / "assets" / "diagram.png").unlink()
            (proj / "assets" / "diagram.png").write_bytes(_TINY_PNG)
            os.symlink(outside, proj / "renders")
            with self.assertRaises(RenderStageError) as ctx2:
                compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_name="stub_dev")
            self.assertEqual(ctx2.exception.code, "RENDER_DIR_SYMLINK_ESCAPE")

    def test_06_layout_overflow_triggers_yaml_comment_preserving_repair_and_stage3_regate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            yaml_path = proj / "03_storyboard.yaml"
            yaml_path.write_text(
                "# TOP COMMENT MUST SURVIVE\n"
                "chapters:\n"
                "  - chapter_id: ch01\n"
                "    beats:\n"
                "      - beat_id: b01  # INLINE COMMENT\n"
                "        title: 过长标题\n",
                encoding="utf-8",
            )

            events: List[str] = []
            sb_obj = StoryboardCompiledArtifact.model_validate(json.loads(sb_path.read_text(encoding="utf-8")))
            tl_obj = TimelineCompiledArtifact.model_validate(json.loads(tl_path.read_text(encoding="utf-8")))
            inner = StubDevRenderBackend(encode_mp4=False)

            class _FailOnceBackend:
                name = "stub_dev"
                def render_chapter(self, **kwargs):
                    ch_id = kwargs["chapter_id"]
                    if ch_id == "ch01" and "failed_once" not in events:
                        events.append("failed_once")
                        raise RenderLayoutError(
                            "RENDER_SAFE_ZONE_COLLISION",
                            "collided with safe zone",
                            chapter_id="ch01",
                            beat_id="b01",
                            failed_checks=[
                                FrameLayoutCheckSchema(
                                    frame_index=0,
                                    ok=False,
                                    safe_zone_collision=True,
                                    reasons=["RENDER_SAFE_ZONE_COLLISION"],
                                )
                            ],
                        )
                    return inner.render_chapter(**kwargs)

            def _repair(ch_id: str, beat_id: str, checks, attempt: int) -> Optional[Dict[str, str]]:
                events.append(f"repair:{ch_id}:{beat_id}:{attempt}")
                return {"title": "精简标题"}

            def _stage3_regate(y_path: Path) -> StoryboardCompiledArtifact:
                events.append("stage3_regate")
                updated_ch01 = sb_obj.chapters[0].model_copy(
                    update={"visual_hash": canonical_json_hash({"repaired": True})}
                )
                return sb_obj.model_copy(update={"chapters": [updated_ch01, sb_obj.chapters[1]]})

            manifest = compile_render_stage(
                sb_obj,
                tl_obj,
                project_dir=proj,
                backend=_FailOnceBackend(),
                storyboard_yaml_path=yaml_path,
                layout_repair_fn=_repair,
                stage3_recompile_fn=_stage3_regate,
            )
            self.assertEqual(events, ["failed_once", "repair:ch01:b01:1", "stage3_regate"])
            self.assertEqual(manifest.chapters[0].beats[0].repair_attempts, 1)
            # Comments preserved in 03_storyboard.yaml!
            yaml_after = yaml_path.read_text(encoding="utf-8")
            self.assertIn("# TOP COMMENT MUST SURVIVE", yaml_after)
            self.assertIn("# INLINE COMMENT", yaml_after)
            self.assertIn("精简标题", yaml_after)

            # Fail-closed when exceeding max_repair_retries=2
            class _AlwaysFailBackend:
                name = "stub_dev"
                def render_chapter(self, **kwargs):
                    raise RenderLayoutError(
                        "RENDER_LAYOUT_OVERFLOW",
                        "still overflowing",
                        chapter_id=kwargs["chapter_id"],
                        beat_id="b01",
                        failed_checks=[
                            FrameLayoutCheckSchema(
                                frame_index=0, ok=False, overflow_y_px=42.0, reasons=["RENDER_LAYOUT_OVERFLOW"]
                            )
                        ],
                    )

            with self.assertRaises(RenderLayoutError) as ctx:
                compile_render_stage(
                    sb_obj,
                    tl_obj,
                    project_dir=proj,
                    backend=_AlwaysFailBackend(),
                    force=True,
                    storyboard_yaml_path=yaml_path,
                    layout_repair_fn=_repair,
                    stage3_recompile_fn=_stage3_regate,
                    max_repair_retries=2,
                )
            self.assertEqual(ctx.exception.code, "RENDER_LAYOUT_OVERFLOW")

    def test_07_incremental_checkpoint_preserves_ch02_on_ch01_edit_and_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            inner = StubDevRenderBackend(encode_mp4=False)
            calls: List[str] = []

            class _CountingBackend:
                name = "stub_dev"
                fail_ch01 = False
                def render_chapter(self, **kwargs):
                    ch_id = kwargs["chapter_id"]
                    calls.append(ch_id)
                    if self.fail_ch01 and ch_id == "ch01":
                        raise RenderError("SIMULATED_CRASH", "boom on ch01")
                    return inner.render_chapter(**kwargs)

            be = _CountingBackend()
            compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_override=be)
            self.assertEqual(calls, ["ch01", "ch02"])

            # Modify ch01 visual_hash and simulate crash during ch01 render
            sb_raw = json.loads(sb_path.read_text(encoding="utf-8"))
            sb_raw["chapters"][0]["visual_hash"] = canonical_json_hash({"ch01_v2": True})
            sb_path.write_text(json.dumps(sb_raw, ensure_ascii=False), encoding="utf-8")

            be.fail_ch01 = True
            with self.assertRaises(RenderError):
                compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_override=be)

            # Recover: ch02 MUST be reused from checkpoint (only ch01 re-rendered)
            calls.clear()
            be.fail_ch01 = False
            compile_render_file(sb_path, timeline_compiled_path=tl_path, backend_override=be)
            self.assertEqual(calls, ["ch01"])

    def test_08_real_ffmpeg_encode_and_cli_render_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            argv = [
                "render",
                str(sb_path),
                "--timeline",
                str(tl_path),
                "--backend",
                "stub_dev",
                "--scale",
                "0.5",
            ]
            if shutil.which("ffmpeg"):
                argv.append("--encode-stub-mp4")
            rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue((proj / "06_render_manifest.json").is_file())
            self.assertGreater((proj / "renders" / "ch01.mp4").stat().st_size, 0)



    def test_09_audit_hardening_regressions(self) -> None:
        from backend.render.layout import compute_scaled_safe_zone_height_px
        from backend.stages.s6_render import _load_asset_manifest, _resolve_media_asset

        # P0-1: --prod rejects missing asset_manifest entry, corrupt manifest, symlinked manifest
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            assets = proj / "assets"
            assets.mkdir()
            (assets / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            with self.assertRaises(RenderStageError) as ctx:
                _resolve_media_asset("ok.png", project_dir=proj, asset_manifest={}, prod=True)
            self.assertEqual(ctx.exception.code, "RENDER_MEDIA_LICENSE_BLOCKED")

            (proj / "asset_manifest.json").write_text("{bad json", encoding="utf-8")
            with self.assertRaises(RenderStageError) as ctx2:
                _load_asset_manifest(proj, prod=True)
            self.assertEqual(ctx2.exception.code, "RENDER_MEDIA_MANIFEST_INVALID")

            # P2-1: .svg is rejected
            (assets / "bad.svg").write_text("<svg><script>alert(1)</script></svg>", encoding="utf-8")
            with self.assertRaises(RenderStageError) as ctx3:
                _resolve_media_asset("bad.svg", project_dir=proj, asset_manifest={}, prod=False)
            self.assertEqual(ctx3.exception.code, "RENDER_MEDIA_UNSUPPORTED_TYPE")

        # P1-1: evaluate_frame_layout rejects NaN/inf/bool overflow (never fail-open)
        style = SubtitleStyleConfig()
        safe = compute_safe_zone_box(canvas_width=1920, canvas_height=1080, safe_zone_bottom_px=compute_scaled_safe_zone_height_px(style, 1080, 1.0))
        badge = compute_scaled_ai_badge_box(style, 1.0)
        clean_box = LayoutBoxSchema(x=100, y=120, width=800, height=400)
        for bad_ov in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                evaluate_frame_layout(
                    frame_index=0,
                    canvas_width=1920,
                    canvas_height=1080,
                    safe_zone_box=safe,
                    ai_badge_box=badge,
                    content_boxes=[clean_box],
                    overflow_x_px=bad_ov,  # type: ignore[arg-type]
                )

        # P2-2: font_family strips newlines and CSS breakout tokens
        html_doc = render_beat_scene_html(
            EditorialCardPayload(title="测试", bullets=["内容"]),
            font_family='Noto Sans"\n} body { background: red; } /*',
        )
        self.assertNotIn("} body {", html_doc)
        self.assertNotIn('font-family: "Noto Sans"\n', html_doc)

        # P2-3: _render_data_chart_body rejects non-finite point values even if Pydantic bypassed
        bad_pt = DataSeriesPoint.model_construct(label="A", value=float("nan"))
        bad_chart = DataChartPayload.model_construct(
            chart_type="bar",
            title="异常图",
            is_illustrative=False,
            points=[bad_pt],
            unit=None,
            caption=None,
            source_note=None,
        )
        with self.assertRaises(ValueError):
            render_beat_scene_html(bad_chart)


    def test_10_breathing_tail_transactional_repair_sha256_and_synthetic_prod_gate(self) -> None:
        from backend.core.storage import sha256_file
        from backend.stages.s6_render import _resolve_media_asset

        # 1) breathing_tail_frames propagated to BeatRenderPlan, BeatRenderRecordSchema & HTML freeze logic
        html_tail = render_beat_scene_html(
            EditorialCardPayload(title="呼吸尾", bullets=["静态定格"]),
            frame_count=90,
            fps=30,
            breathing_tail_frames=15,
        )
        self.assertIn('data-breathing-tail-frames="15"', html_tail)
        self.assertIn("var tail = Math.max(0, Math.min(total - 1, 15));", html_tail)
        self.assertIn("var activeFrames = Math.max(1, total - tail);", html_tail)
        with self.assertRaises(ValueError):
            render_beat_scene_html(
                EditorialCardPayload(title="呼吸尾", bullets=["静态定格"]),
                breathing_tail_frames=-1,
            )
        with self.assertRaises(ValueError):
            render_beat_scene_html(
                EditorialCardPayload(title="呼吸尾", bullets=["静态定格"]),
                breathing_tail_frames=True,  # type: ignore[arg-type]
            )

        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            tl_raw = json.loads(tl_path.read_text(encoding="utf-8"))
            ch0 = tl_raw["chapters"][0]
            ch0["chapter_slot_dur_ms"] += 500
            ch0["breathing_tail_ms"] = 500
            ch0["breathing_tail_frames"] = 15
            ch0["beats"][-1]["slot_end_ms"] += 500
            ch0["beats"][-1]["slot_dur_ms"] += 500
            ch0["beats"][-1]["end_frame"] += 15
            ch0["beats"][-1]["frame_count"] += 15
            ch0["beats"][-1]["breathing_tail_ms"] = 500
            ch0["beats"][-1]["breathing_tail_frames"] = 15
            tl_path.write_text(json.dumps(tl_raw, ensure_ascii=False), encoding="utf-8")
            manifest = compile_render_file(
                sb_path,
                timeline_compiled_path=tl_path,
                backend_override=StubDevRenderBackend(encode_mp4=False),
            )
            # ch01 last beat b03 has breathing_tail_frames=15 in fixture
            ch01_b03 = manifest.chapters[0].beats[-1]
            self.assertEqual(ch01_b03.breathing_tail_frames, 15)
            scene_html = (proj / ch01_b03.scene_html_path).read_text(encoding="utf-8")
            self.assertIn('data-breathing-tail-frames="15"', scene_html)

        # 2) Transactional Auto-Repair: failed Stage 3 recompile leaves 03_storyboard.yaml untouched;
        #    successful repair writes .bak with original bytes and leaves no .tmp.yaml
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            sb_yaml = proj / "03_storyboard.yaml"
            orig_yaml_text = (
                "schema_version: '1.0'\n"
                "chapters:\n"
                "  - chapter_id: ch01\n"
                "    theme_id: editorial_light\n"
                "    beats:\n"
                "      - beat_id: b01\n"
                "        payload:\n"
                "          primitive: editorial_card\n"
                "          # KEEP_THIS_COMMENT\n"
                "          title: 原始标题\n"
                "          bullets: [原始要点]\n"
            )
            sb_yaml.write_text(orig_yaml_text, encoding="utf-8")
            sb_art = StoryboardCompiledArtifact.model_validate_json(sb_path.read_text(encoding="utf-8"))
            tl_art = TimelineCompiledArtifact.model_validate_json(tl_path.read_text(encoding="utf-8"))

            class _AlwaysOverflowBackend(StubDevRenderBackend):
                name = "always_ov"
                def render_chapter(self, **kwargs):
                    raise RenderLayoutError(
                        "RENDER_LAYOUT_OVERFLOW",
                        "overflow",
                        chapter_id="ch01",
                        beat_id="b01",
                        failed_checks=[],
                    )

            def _bad_recompile(_p: Path) -> StoryboardCompiledArtifact:
                raise RuntimeError("STAGE3_SCHEMA_REJECTED")

            with self.assertRaises(RuntimeError):
                compile_render_stage(
                    sb_art,
                    tl_art,
                    project_dir=proj,
                    backend=_AlwaysOverflowBackend(encode_mp4=False),
                    storyboard_yaml_path=sb_yaml,
                    layout_repair_fn=lambda ch, b, chk, att: {"payload": {"primitive": "editorial_card", "title": "坏补丁", "bullets": ["x"]}},
                    stage3_recompile_fn=_bad_recompile,
                )
            # Original YAML untouched, no .bak, no leftover .tmp.yaml
            self.assertEqual(sb_yaml.read_text(encoding="utf-8"), orig_yaml_text)
            self.assertFalse((proj / "03_storyboard.yaml.bak").exists())
            self.assertEqual(list(proj.glob("*.tmp.yaml")), [])

            # Now succeed on attempt 1 -> .bak created with original bytes, YAML updated, no .tmp.yaml
            class _FailOnceBackend(StubDevRenderBackend):
                name = "fail_once_tx"
                calls = 0
                def render_chapter(self, **kwargs):
                    self.calls += 1
                    if self.calls == 1 and kwargs["chapter_id"] == "ch01":
                        raise RenderLayoutError(
                            "RENDER_LAYOUT_OVERFLOW",
                            "overflow",
                            chapter_id="ch01",
                            beat_id="b01",
                            failed_checks=[],
                        )
                    return super().render_chapter(**kwargs)

            compile_render_stage(
                sb_art,
                tl_art,
                project_dir=proj,
                backend=_FailOnceBackend(encode_mp4=False),
                storyboard_yaml_path=sb_yaml,
                layout_repair_fn=lambda ch, b, chk, att: {"payload": {"primitive": "editorial_card", "title": "精简标题", "bullets": ["短"]}},
                stage3_recompile_fn=lambda _p: sb_art,
            )
            self.assertTrue((proj / "03_storyboard.yaml.bak").is_file())
            self.assertEqual((proj / "03_storyboard.yaml.bak").read_text(encoding="utf-8"), orig_yaml_text)
            self.assertIn("精简标题", sb_yaml.read_text(encoding="utf-8"))
            self.assertEqual(list(proj.glob("*.tmp.yaml")), [])

        # 3) _resolve_media_asset verifies sha256 against asset_manifest.json
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            assets = proj / "assets"
            assets.mkdir()
            png_p = assets / "hero.png"
            png_p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 32)
            missing_sha_manifest = {"hero.png": {"asset_id": "hero.png", "license": "cc0", "sha256": ""}}
            with self.assertRaises(RenderStageError) as ctx_missing_sha:
                _resolve_media_asset("hero.png", project_dir=proj, asset_manifest=missing_sha_manifest, prod=True)
            self.assertEqual(ctx_missing_sha.exception.code, "RENDER_MEDIA_SHA256_MISSING")

            bad_manifest = {"hero.png": {"asset_id": "hero.png", "license": "cc0", "sha256": "0" * 64}}
            with self.assertRaises(RenderStageError) as ctx_sha:
                _resolve_media_asset("hero.png", project_dir=proj, asset_manifest=bad_manifest, prod=True)
            self.assertEqual(ctx_sha.exception.code, "RENDER_MEDIA_SHA256_MISMATCH")

            good_sha = sha256_file(png_p)
            good_manifest = {"hero.png": {"asset_id": "hero.png", "license": "cc0", "sha256": good_sha}}
            _, actual_sha, uri = _resolve_media_asset("hero.png", project_dir=proj, asset_manifest=good_manifest, prod=True)
            self.assertEqual(actual_sha, good_sha)
            self.assertTrue(uri.startswith("data:image/png;base64,"))

        # 4) --prod blocks upstream DEV_SYNTHETIC_ALIGNER_USED / dev_only synthetic timeline with zero side effects
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            sb_art = StoryboardCompiledArtifact.model_validate_json(sb_path.read_text(encoding="utf-8"))
            tl_raw = json.loads(tl_path.read_text(encoding="utf-8"))
            tl_raw["chapters"][0]["warnings"] = ["DEV_SYNTHETIC_ALIGNER_USED: proportional synthetic alignment (dev-only)."]
            tl_synth = TimelineCompiledArtifact.model_validate(tl_raw)

            class _ProdLikeBackend(StubDevRenderBackend):
                name = "playwright_cdp"

            with self.assertRaises(RenderStageError) as ctx_syn:
                compile_render_stage(
                    sb_art,
                    tl_synth,
                    project_dir=proj,
                    backend=_ProdLikeBackend(encode_mp4=False),
                    prod=True,
                )
            self.assertEqual(ctx_syn.exception.code, "SYNTHETIC_TIMELINE_FORBIDDEN_IN_PROD")
            self.assertFalse((proj / "renders").exists())
            self.assertFalse((proj / "06_render_manifest.json").exists())


    def test_11_pipe_deadlock_broken_pipe_deferred_commit_and_offline_font_face(self) -> None:
        import base64
        import os
        import subprocess
        import sys
        import types
        from unittest import mock

        from backend.render.engine import PlaywrightCdpRenderBackend

        # 1) Offline @font-face injection in render_beat_scene_html when fonts_dir has cached OTFs
        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp) / "fonts"
            fdir.mkdir()
            (fdir / "NotoSansCJKsc-Regular.otf").write_bytes(b"OTTO" + b"\x00" * 16)
            (fdir / "NotoSansCJKsc-Bold.otf").write_bytes(b"OTTO" + b"\x00" * 16)
            html_with_fonts = render_beat_scene_html(
                EditorialCardPayload(title="离线字体", bullets=["绑定测试"]),
                font_family="Noto Sans CJK SC",
                fonts_dir=fdir,
            )
            self.assertIn("@font-face", html_with_fonts)
            self.assertIn("NotoSansCJKsc-Regular.otf", html_with_fonts)
            self.assertIn("NotoSansCJKsc-Bold.otf", html_with_fonts)
            self.assertIn("font-weight: 400", html_with_fonts)
            self.assertIn("font-weight: 700", html_with_fonts)

        # 2) Deferred Auto-Repair commit: if layout QA STILL fails after Stage 3 passes and exhausts retries,
        #    03_storyboard.yaml on disk MUST remain byte-for-byte untouched (no dirty write, no .bak, no .tmp.yaml)
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            sb_path, tl_path = _make_six_primitive_project(proj)
            sb_yaml = proj / "03_storyboard.yaml"
            orig_yaml_text = (
                "schema_version: '1.0'\n"
                "chapters:\n"
                "  - chapter_id: ch01\n"
                "    theme_id: editorial_light\n"
                "    beats:\n"
                "      - beat_id: b01\n"
                "        payload:\n"
                "          primitive: editorial_card\n"
                "          # ORIGINAL_MUST_SURVIVE\n"
                "          title: 原始标题\n"
                "          bullets: [原始要点]\n"
            )
            sb_yaml.write_text(orig_yaml_text, encoding="utf-8")
            sb_art = StoryboardCompiledArtifact.model_validate_json(sb_path.read_text(encoding="utf-8"))
            tl_art = TimelineCompiledArtifact.model_validate_json(tl_path.read_text(encoding="utf-8"))

            class _StillOverflowBackend(StubDevRenderBackend):
                name = "still_ov"
                def render_chapter(self, **kwargs):
                    raise RenderLayoutError(
                        "RENDER_LAYOUT_OVERFLOW",
                        "still overflowing after patch",
                        chapter_id="ch01",
                        beat_id="b01",
                        failed_checks=[],
                    )

            with self.assertRaises(RenderLayoutError):
                compile_render_stage(
                    sb_art,
                    tl_art,
                    project_dir=proj,
                    backend=_StillOverflowBackend(encode_mp4=False),
                    storyboard_yaml_path=sb_yaml,
                    layout_repair_fn=lambda ch, b, chk, att: {
                        "payload": {"primitive": "editorial_card", "title": f"补丁{att}", "bullets": ["短"]}
                    },
                    stage3_recompile_fn=lambda _p: sb_art,
                    max_repair_retries=2,
                )
            self.assertEqual(sb_yaml.read_text(encoding="utf-8"), orig_yaml_text)
            self.assertFalse((proj / "03_storyboard.yaml.bak").exists())
            self.assertEqual(list(proj.glob("*.tmp.yaml")), [])

        # 3) PlaywrightCdpRenderBackend: stdout=DEVNULL, stderr=file (not PIPE), start_new_session=True,
        #    BrokenPipeError -> RenderError("FFMPEG_ENCODE_FAILED") with stderr diagnostics, and add_style_tag
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            fdir = proj / "fonts"
            fdir.mkdir()
            (fdir / "NotoSansCJKsc-Regular.otf").write_bytes(b"OTTO" + b"\x00" * 16)
            out_mp4 = proj / "ch01.mp4"
            observed: Dict[str, Any] = {"style_tags": [], "popen_kwargs": None}

            class _FakePage:
                def set_content(self, html, wait_until="load"):
                    pass
                def add_style_tag(self, content=""):
                    observed["style_tags"].append(content)
                def evaluate(self, expr, arg=None):
                    if "scrollWidth" in expr:
                        return {
                            "overflow_x_px": 0.0,
                            "overflow_y_px": 0.0,
                            "fonts_ready": True,
                            "missing_glyphs": False,
                            "content_boxes": [{"x": 100, "y": 100, "width": 500, "height": 200}],
                        }
                    return {"frame": 0, "progress": 1.0}
                def close(self):
                    pass

            class _FakeCdp:
                def send(self, method, params=None):
                    return {"data": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")}

            class _FakeContext:
                def new_page(self):
                    return _FakePage()
                def new_cdp_session(self, page):
                    return _FakeCdp()
                def close(self):
                    pass

            class _FakeBrowser:
                def new_context(self, **kwargs):
                    return _FakeContext()
                def close(self):
                    pass

            class _FakeChromium:
                def launch(self, **kwargs):
                    observed["launch_args"] = kwargs.get("args", [])
                    return _FakeBrowser()

            class _FakePwCtx:
                def __enter__(self):
                    return types.SimpleNamespace(chromium=_FakeChromium())
                def __exit__(self, *args):
                    return False

            fake_pw_mod = types.ModuleType("playwright.sync_api")
            fake_pw_mod.sync_playwright = lambda: _FakePwCtx()  # type: ignore[attr-defined]
            fake_pw_pkg = types.ModuleType("playwright")
            fake_pw_pkg.sync_api = fake_pw_mod  # type: ignore[attr-defined]

            class _BrokenStdin:
                closed = False
                def write(self, data):
                    raise BrokenPipeError("pipe closed early")
                def close(self):
                    self.closed = True

            class _FakeProc:
                pid = 999999
                returncode = 1
                stdout = None
                stderr = None
                def __init__(self, stderr_fh):
                    self.stdin = _BrokenStdin()
                    stderr_fh.write(b"x264 encoder init failed: invalid preset\n")
                    stderr_fh.flush()
                def poll(self):
                    return 1
                def wait(self, timeout=None):
                    return 1

            def _fake_popen(cmd, **kwargs):
                observed["popen_kwargs"] = kwargs
                return _FakeProc(kwargs["stderr"])

            from backend.render.engine import BeatRenderPlan
            sb_beat = BeatStoryboardSchema(
                chapter_id="ch01",
                beat_id="b01",
                payload=EditorialCardPayload(title="T", bullets=["B"]),
            )
            bp = BeatRenderPlan(
                chapter_id="ch01",
                beat_id="b01",
                beat_storyboard=sb_beat,
                start_frame=0,
                end_frame=3,
                frame_count=3,
                max_subtitle_lines=1,
                safe_zone_bottom_px=216,
                check_frames=[0, 2],
                scene_html=render_beat_scene_html(sb_beat.payload),
            )
            be = PlaywrightCdpRenderBackend(ffmpeg_bin="ffmpeg", fonts_dir=fdir)
            with mock.patch.dict(
                sys.modules,
                {"playwright": fake_pw_pkg, "playwright.sync_api": fake_pw_mod},
            ), mock.patch("backend.render.engine.shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                "backend.render.engine.subprocess.Popen", side_effect=_fake_popen
            ):
                with self.assertRaises(RenderError) as ctx_bp:
                    be.render_chapter(
                        chapter_id="ch01",
                        beat_plans=[bp],
                        output_mp4_path=out_mp4,
                        width=1920,
                        height=1080,
                        fps=30,
                        ai_badge_box_px=None,
                    )
            self.assertEqual(ctx_bp.exception.code, "FFMPEG_ENCODE_FAILED")
            self.assertIn("x264 encoder init failed", ctx_bp.exception.message)
            self.assertEqual(observed["popen_kwargs"]["stdout"], subprocess.DEVNULL)
            self.assertNotEqual(observed["popen_kwargs"]["stderr"], subprocess.PIPE)
            if os.name == "posix":
                self.assertTrue(observed["popen_kwargs"].get("start_new_session"))
            self.assertIn("--allow-file-access-from-files", observed["launch_args"])
            self.assertTrue(any("@font-face" in s for s in observed["style_tags"]))
            self.assertEqual(list(proj.glob("*.stderr.*.log")), [])

if __name__ == "__main__":
    unittest.main()
