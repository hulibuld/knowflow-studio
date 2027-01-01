"""Stage 6a render kernel: Playwright+CDP backend and dev-only deterministic stub backend."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Protocol, Sequence

from backend.core.lock import ProcessTreeGuard, terminate_process_tree
from backend.core.storage import sha256_file
from backend.templates.primitives import build_offline_font_face_css
from backend.render.layout import (
    DOM_LAYOUT_PROBE_JS,
    compute_safe_zone_box,
    evaluate_frame_layout,
)
from backend.schemas.render import FrameLayoutCheckSchema, LayoutBoxSchema
from backend.schemas.storyboard import BeatStoryboardSchema


class RenderError(RuntimeError):
    """Structured Stage 6a render engine error."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class RenderLayoutError(RenderError):
    """Fail-closed layout overflow / safe-zone / AI-badge collision error for a specific Beat."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        chapter_id: str,
        beat_id: str,
        failed_checks: Sequence[FrameLayoutCheckSchema],
    ) -> None:
        self.chapter_id = chapter_id
        self.beat_id = beat_id
        self.failed_checks = list(failed_checks)
        super().__init__(code, message)


@dataclass(frozen=True)
class BeatRenderPlan:
    """Prepared deterministic HTML scene & timing plan for one Beat."""

    chapter_id: str
    beat_id: str
    beat_storyboard: BeatStoryboardSchema
    start_frame: int
    end_frame: int
    frame_count: int
    max_subtitle_lines: Literal[1, 2]
    safe_zone_bottom_px: int
    check_frames: List[int]
    scene_html: str
    scene_html_rel: Optional[str] = None
    illustrative_badge_rendered: bool = False
    breathing_tail_frames: int = 0


@dataclass
class ChapterRenderBackendResult:
    """Output of rendering one chapter to an MP4 file."""

    video_path: Path
    video_sha256: str
    frame_count: int
    layout_checks_by_beat: Dict[str, List[FrameLayoutCheckSchema]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class RenderBackend(Protocol):
    """Protocol implemented by Playwright+CDP and dev/test render backends."""

    name: str

    def render_chapter(
        self,
        *,
        chapter_id: str,
        beat_plans: Sequence[BeatRenderPlan],
        output_mp4_path: Path,
        width: int,
        height: int,
        fps: int,
        ai_badge_box_px: Optional[Dict[str, int]],
        prod: bool = False,
    ) -> ChapterRenderBackendResult:
        """Validate `check_frames` layout & render all chapter beats into `output_mp4_path`."""
        ...


def _first_layout_error_code(checks: Sequence[FrameLayoutCheckSchema]) -> str:
    for chk in checks:
        if chk.safe_zone_collision:
            return "RENDER_SAFE_ZONE_COLLISION"
        if chk.ai_badge_collision:
            return "RENDER_AI_BADGE_COLLISION"
        if chk.missing_glyphs:
            return "RENDER_MISSING_GLYPHS"
        if not chk.fonts_ready:
            return "RENDER_FONTS_NOT_READY"
        if chk.overflow_x_px > 0 or chk.overflow_y_px > 0:
            return "RENDER_LAYOUT_OVERFLOW"
    return "RENDER_LAYOUT_FAILED"


def _encode_solid_mp4_ffmpeg(
    *,
    output_mp4_path: Path,
    width: int,
    height: int,
    fps: int,
    frame_count: int,
    bg_hex: str = "0xF7F5F0",
) -> None:
    """Encode a real CFR yuv420p +faststart MP4 via FFmpeg lavfi (used by dev/stub backend)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFMPEG_NOT_FOUND", "ffmpeg executable not found on PATH.")
    dur_s = max(1.0 / float(fps), float(frame_count) / float(fps))
    tmp_path = output_mp4_path.parent / f".{output_mp4_path.name}.tmp.{id(output_mp4_path)}.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={bg_hex}:s={width}x{height}:r={fps}:d={dur_s:.6f}",
        "-frames:v",
        str(int(frame_count)),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(int(fps)),
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp_path.is_file():
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RenderError(
            "FFMPEG_ENCODE_FAILED",
            f"FFmpeg encode failed (rc={proc.returncode}): {(proc.stderr or '').strip()[:300]}",
        )
    tmp_path.replace(output_mp4_path)


class PlaywrightCdpRenderBackend:
    """Production Playwright + Chromium CDP frame-by-frame renderer piped to FFmpeg."""

    name: str = "playwright-cdp"

    def __init__(
        self,
        *,
        headless: bool = True,
        ffmpeg_bin: Optional[str] = None,
        crf: int = 18,
        preset: str = "medium",
        fonts_dir: Optional[Path | str] = "~/.cache/knowflow/fonts",
        font_family: str = "Noto Sans CJK SC",
    ) -> None:
        self.headless = bool(headless)
        self.ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
        self.crf = int(crf)
        self.preset = str(preset)
        self.fonts_dir = fonts_dir
        self.font_family = font_family

    def render_chapter(
        self,
        *,
        chapter_id: str,
        beat_plans: Sequence[BeatRenderPlan],
        output_mp4_path: Path,
        width: int,
        height: int,
        fps: int,
        ai_badge_box_px: Optional[Dict[str, int]],
        prod: bool = False,
    ) -> ChapterRenderBackendResult:
        del prod
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RenderError(
                "PLAYWRIGHT_NOT_INSTALLED",
                "Playwright is not installed. Install optional render extra (`pip install playwright && playwright install chromium`) or run `knowflow setup`.",
            ) from exc

        if not shutil.which(self.ffmpeg_bin):
            raise RenderError("FFMPEG_NOT_FOUND", f"ffmpeg executable not found: {self.ffmpeg_bin}")

        total_frames = sum(bp.frame_count for bp in beat_plans)
        if total_frames <= 0:
            raise RenderError("RENDER_EMPTY_CHAPTER", f"Chapter {chapter_id} has 0 frames.")

        ai_box_schema = (
            LayoutBoxSchema(
                x=float(ai_badge_box_px["x"]),
                y=float(ai_badge_box_px["y"]),
                width=float(ai_badge_box_px["width"]),
                height=float(ai_badge_box_px["height"]),
            )
            if ai_badge_box_px
            else None
        )

        layout_checks_by_beat: Dict[str, List[FrameLayoutCheckSchema]] = {}
        tmp_mp4 = output_mp4_path.parent / f".{output_mp4_path.name}.tmp.{id(beat_plans)}.mp4"

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=self.headless,
                args=[
                    "--disable-dev-shm-usage",
                    "--font-render-hinting=none",
                    "--enable-gpu-rasterization",
                    "--allow-file-access-from-files",
                ],
            )
            context = None
            page = None
            try:
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                page = context.new_page()
                cdp = context.new_cdp_session(page)
                offline_font_css = build_offline_font_face_css(
                    self.font_family, fonts_dir=self.fonts_dir
                )
                # Pass 1: Layout & collision QA across ALL check_frames BEFORE encoding
                for bp in beat_plans:
                    page.set_content(bp.scene_html, wait_until="load")
                    if offline_font_css and "@font-face" not in bp.scene_html and hasattr(page, "add_style_tag"):
                        page.add_style_tag(content=offline_font_css)
                    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                    safe_box = compute_safe_zone_box(
                        canvas_width=width,
                        canvas_height=height,
                        safe_zone_bottom_px=bp.safe_zone_bottom_px,
                    )
                    checks: List[FrameLayoutCheckSchema] = []
                    for cf in bp.check_frames:
                        page.evaluate(
                            "([f, total, r]) => window.__knowflowSetFrame(f, total, r)",
                            [cf, bp.frame_count, fps],
                        )
                        probe = page.evaluate(DOM_LAYOUT_PROBE_JS)
                        c_boxes = [
                            LayoutBoxSchema(
                                x=float(b["x"]),
                                y=float(b["y"]),
                                width=float(b["width"]),
                                height=float(b["height"]),
                            )
                            for b in (probe.get("content_boxes") or [])
                        ]
                        chk = evaluate_frame_layout(
                            frame_index=cf,
                            canvas_width=width,
                            canvas_height=height,
                            safe_zone_box=safe_box,
                            ai_badge_box=ai_box_schema,
                            content_boxes=c_boxes,
                            overflow_x_px=float(probe.get("overflow_x_px") or 0.0),
                            overflow_y_px=float(probe.get("overflow_y_px") or 0.0),
                            fonts_ready=bool(probe.get("fonts_ready", True)),
                            missing_glyphs=bool(probe.get("missing_glyphs", False)),
                        )
                        checks.append(chk)
                    layout_checks_by_beat[bp.beat_id] = checks
                    failed = [c for c in checks if not c.ok]
                    if failed:
                        code = _first_layout_error_code(failed)
                        raise RenderLayoutError(
                            code,
                            f"Beat ({chapter_id}, {bp.beat_id}) failed layout QA: {failed[0].reasons}",
                            chapter_id=chapter_id,
                            beat_id=bp.beat_id,
                            failed_checks=failed,
                        )

                # Pass 2: Deterministic CDP frame capture piped directly into FFmpeg
                ffmpeg_cmd = [
                    self.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-r",
                    str(int(fps)),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-crf",
                    str(self.crf),
                    "-preset",
                    self.preset,
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    str(int(fps)),
                    "-movflags",
                    "+faststart",
                    str(tmp_mp4),
                ]
                stderr_tmp = output_mp4_path.parent / f".{output_mp4_path.name}.stderr.{id(beat_plans)}.log"

                def _read_stderr_log() -> str:
                    try:
                        if stderr_tmp.is_file():
                            return stderr_tmp.read_text(encoding="utf-8", errors="replace").strip()[:500]
                    except Exception:
                        pass
                    return ""

                try:
                    with open(stderr_tmp, "w+b") as stderr_fh, ProcessTreeGuard(
                        install_signal_handlers=False
                    ) as proc_guard:
                        popen_kwargs: Dict[str, Any] = {
                            "stdin": subprocess.PIPE,
                            "stdout": subprocess.DEVNULL,
                            "stderr": stderr_fh,
                        }
                        if os.name == "posix":
                            popen_kwargs["start_new_session"] = True
                        proc = proc_guard.track(subprocess.Popen(ffmpeg_cmd, **popen_kwargs))
                        assert proc.stdin is not None
                        try:
                            for bp in beat_plans:
                                if bp.frame_count <= 0:
                                    continue
                                page.set_content(bp.scene_html, wait_until="load")
                                if (
                                    offline_font_css
                                    and "@font-face" not in bp.scene_html
                                    and hasattr(page, "add_style_tag")
                                ):
                                    page.add_style_tag(content=offline_font_css)
                                page.evaluate(
                                    "() => document.fonts ? document.fonts.ready : Promise.resolve()"
                                )
                                for f_idx in range(bp.frame_count):
                                    page.evaluate(
                                        "([f, total, r]) => window.__knowflowSetFrame(f, total, r)",
                                        [f_idx, bp.frame_count, fps],
                                    )
                                    shot = cdp.send("Page.captureScreenshot", {"format": "png"})
                                    png_bytes = base64.b64decode(shot["data"])
                                    proc.stdin.write(png_bytes)
                            proc.stdin.close()
                            proc.wait(timeout=300)
                        except BrokenPipeError as exc:
                            try:
                                if not proc.stdin.closed:
                                    proc.stdin.close()
                            except Exception:
                                pass
                            try:
                                proc.wait(timeout=10)
                            except Exception:
                                terminate_process_tree(proc)
                            stderr_fh.flush()
                            if tmp_mp4.exists():
                                tmp_mp4.unlink(missing_ok=True)
                            err_msg = _read_stderr_log() or str(exc)
                            raise RenderError(
                                "FFMPEG_ENCODE_FAILED",
                                f"FFmpeg pipe broken: {err_msg}",
                            ) from exc
                        except Exception:
                            terminate_process_tree(proc)
                            if tmp_mp4.exists():
                                tmp_mp4.unlink(missing_ok=True)
                            raise
                        stderr_fh.flush()
                        if proc.returncode != 0 or not tmp_mp4.is_file():
                            if tmp_mp4.exists():
                                tmp_mp4.unlink(missing_ok=True)
                            err_msg = _read_stderr_log()
                            raise RenderError(
                                "FFMPEG_ENCODE_FAILED",
                                f"FFmpeg pipe failed (rc={proc.returncode}): {err_msg}",
                            )
                finally:
                    if stderr_tmp.exists():
                        stderr_tmp.unlink(missing_ok=True)
                tmp_mp4.replace(output_mp4_path)
            finally:
                # Reclaim browser memory per chapter (nested finally guarantees browser.close())
                try:
                    if page is not None:
                        page.close()
                finally:
                    try:
                        if context is not None:
                            context.close()
                    finally:
                        browser.close()

        return ChapterRenderBackendResult(
            video_path=output_mp4_path,
            video_sha256=sha256_file(output_mp4_path),
            frame_count=total_frames,
            layout_checks_by_beat=layout_checks_by_beat,
            warnings=[],
        )


class StubDevRenderBackend:
    """Dev/test-only deterministic render backend (strictly forbidden in `--prod`).

    Runs deterministic geometric safe-zone & AI-badge layout checks on every `check_frames`
    and writes either a real CFR yuv420p MP4 via FFmpeg (`encode_mp4=True`) or a tiny
    deterministic placeholder artifact (`encode_mp4=False`) for fast unit tests.
    """

    name: str = "stub_dev"

    def __init__(self, *, encode_mp4: bool = False) -> None:
        self.encode_mp4 = bool(encode_mp4)

    def render_chapter(
        self,
        *,
        chapter_id: str,
        beat_plans: Sequence[BeatRenderPlan],
        output_mp4_path: Path,
        width: int,
        height: int,
        fps: int,
        ai_badge_box_px: Optional[Dict[str, int]],
        prod: bool = False,
    ) -> ChapterRenderBackendResult:
        if prod:
            raise RenderError(
                "STUB_RENDERER_FORBIDDEN_IN_PROD",
                "StubDevRenderBackend is strictly dev-only and forbidden when --prod is enabled.",
            )
        total_frames = sum(bp.frame_count for bp in beat_plans)
        if total_frames <= 0:
            raise RenderError("RENDER_EMPTY_CHAPTER", f"Chapter {chapter_id} has 0 frames.")

        ai_box_schema = (
            LayoutBoxSchema(
                x=float(ai_badge_box_px["x"]),
                y=float(ai_badge_box_px["y"]),
                width=float(ai_badge_box_px["width"]),
                height=float(ai_badge_box_px["height"]),
            )
            if ai_badge_box_px
            else None
        )

        scale = width / 1920.0
        pad_top = max(24, int(round(92 * scale)))
        pad_side = max(32, int(round(120 * scale)))

        layout_checks_by_beat: Dict[str, List[FrameLayoutCheckSchema]] = {}
        for bp in beat_plans:
            pad_bottom = max(24, int(round(bp.safe_zone_bottom_px + 24 * scale)))
            avail_h = max(0.0, float(height - pad_top - pad_bottom))
            avail_w = max(0.0, float(width - 2 * pad_side))
            # Geometric estimate of card content bounding box
            card_box = LayoutBoxSchema(
                x=float(pad_side),
                y=float(pad_top),
                width=avail_w,
                height=avail_h,
            )
            safe_box = compute_safe_zone_box(
                canvas_width=width,
                canvas_height=height,
                safe_zone_bottom_px=bp.safe_zone_bottom_px,
            )
            overflow_y = max(0.0, float(pad_top + pad_bottom + 120 * scale - height))
            checks: List[FrameLayoutCheckSchema] = []
            for cf in bp.check_frames:
                chk = evaluate_frame_layout(
                    frame_index=cf,
                    canvas_width=width,
                    canvas_height=height,
                    safe_zone_box=safe_box,
                    ai_badge_box=ai_box_schema,
                    content_boxes=[card_box],
                    overflow_x_px=0.0,
                    overflow_y_px=overflow_y,
                    fonts_ready=True,
                    missing_glyphs=False,
                )
                checks.append(chk)
            layout_checks_by_beat[bp.beat_id] = checks
            failed = [c for c in checks if not c.ok]
            if failed:
                code = _first_layout_error_code(failed)
                raise RenderLayoutError(
                    code,
                    f"Beat ({chapter_id}, {bp.beat_id}) failed layout QA: {failed[0].reasons}",
                    chapter_id=chapter_id,
                    beat_id=bp.beat_id,
                    failed_checks=failed,
                )

        if self.encode_mp4:
            _encode_solid_mp4_ffmpeg(
                output_mp4_path=output_mp4_path,
                width=width,
                height=height,
                fps=fps,
                frame_count=total_frames,
            )
        else:
            # Deterministic fast stub bytes (atomic write) for unit tests
            with tempfile.NamedTemporaryFile(
                dir=output_mp4_path.parent, delete=False, prefix=".stub_", suffix=".mp4"
            ) as tf:
                payload = (
                    f"KNOWFLOW_STUB_MP4|{chapter_id}|{width}x{height}@{fps}|{total_frames}|"
                    + ",".join(f"{bp.beat_id}:{bp.frame_count}" for bp in beat_plans)
                ).encode("utf-8")
                tf.write(payload)
                tmp_name = Path(tf.name)
            tmp_name.replace(output_mp4_path)

        return ChapterRenderBackendResult(
            video_path=output_mp4_path,
            video_sha256=sha256_file(output_mp4_path),
            frame_count=total_frames,
            layout_checks_by_beat=layout_checks_by_beat,
            warnings=["DEV_STUB_RENDERER_USED: deterministic dev-only stub render backend."],
        )
