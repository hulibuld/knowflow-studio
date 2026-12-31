"""`knowflow setup` — Cache asset provisioning (`~/.cache/knowflow/`) aligned with ADR-001.

Provisions:
1. Render runtime strictly per ADR-001 (preset: `playwright-cdp`; final lock pending S0-2).
2. `Noto Sans CJK SC` (`Regular` + `Bold` weights only) + `OFL.txt` + pinned SHA-256 verification
   (defaults to official `notofonts/noto-cjk` `Sans2.004` release; overridable via
   `--font-source-dir` or `--font-base-url` / `KNOWFLOW_FONT_BASE_URL`).
3. Explicit CC0 BGM/SFX starter pack:
   - `audio/bgm/room_tone_cc0.wav`: true `-55 dBFS` Voss-McCartney pink noise (2s loopable)
   - `audio/bgm/ambient_pad_cc0.wav`: starter placeholder synth pad (4s, replace before M1-6 prod video)
   - `audio/sfx/soft_tick_cc0.wav`: starter placeholder UI tick (0.12s, replace before M1-6 prod video)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.hardware import DEFAULT_CACHE_DIR, verify_cache_integrity
from backend.core.storage import atomic_write_bytes, atomic_write_json, sha256_bytes

ADR_001_RENDER_STACK = "playwright-cdp"
ADR_001_STATUS = "proposed_pending_s0_2_live_benchmark"

NOTO_CJK_RELEASE_TAG = "Sans2.004"
_NOTO_RAW_BASE = f"https://raw.githubusercontent.com/notofonts/noto-cjk/{NOTO_CJK_RELEASE_TAG}"


@dataclass(frozen=True)
class CacheAssetSpec:
    asset_id: str
    section: str  # "fonts" or "audio"
    rel_path: str
    filename: str
    license: str
    expected_sha256: Optional[str] = None
    default_url: Optional[str] = None
    starter_placeholder: bool = False


FONT_SPECS: List[CacheAssetSpec] = [
    CacheAssetSpec(
        asset_id="noto_sans_cjk_sc_regular",
        section="fonts",
        rel_path="fonts/NotoSansCJKsc-Regular.otf",
        filename="NotoSansCJKsc-Regular.otf",
        license="OFL-1.1",
        expected_sha256="2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b",
        default_url=f"{_NOTO_RAW_BASE}/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
    ),
    CacheAssetSpec(
        asset_id="noto_sans_cjk_sc_bold",
        section="fonts",
        rel_path="fonts/NotoSansCJKsc-Bold.otf",
        filename="NotoSansCJKsc-Bold.otf",
        license="OFL-1.1",
        expected_sha256="b5f0d1a190a7f9b43c310a8850630af12553df32c4c050543f9059732d9b4c0a",
        default_url=f"{_NOTO_RAW_BASE}/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf",
    ),
    CacheAssetSpec(
        asset_id="noto_sans_cjk_ofl",
        section="fonts",
        rel_path="fonts/OFL.txt",
        filename="OFL.txt",
        license="OFL-1.1",
        expected_sha256="6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2",
        default_url=f"{_NOTO_RAW_BASE}/LICENSE",
    ),
]

# Explicit CC0 starter audio entries (no unknown-license assets ever permitted)
CC0_AUDIO_SPECS: List[CacheAssetSpec] = [
    CacheAssetSpec(
        asset_id="cc0_room_tone_minus55dbfs",
        section="audio",
        rel_path="audio/bgm/room_tone_cc0.wav",
        filename="room_tone_cc0.wav",
        license="CC0-1.0",
        starter_placeholder=False,
    ),
    CacheAssetSpec(
        asset_id="cc0_ambient_pad_bgm",
        section="audio",
        rel_path="audio/bgm/ambient_pad_cc0.wav",
        filename="ambient_pad_cc0.wav",
        license="CC0-1.0",
        starter_placeholder=True,
    ),
    CacheAssetSpec(
        asset_id="cc0_soft_tick_sfx",
        section="audio",
        rel_path="audio/sfx/soft_tick_cc0.wav",
        filename="soft_tick_cc0.wav",
        license="CC0-1.0",
        starter_placeholder=True,
    ),
]


def _generate_pink_noise_samples(n_frames: int, *, seed: int = 20260101, target_rms: float = 0.00178) -> List[int]:
    """Deterministic Voss-McCartney pink noise normalized to target RMS (~ -55 dBFS)."""
    rng = random.Random(seed)
    n_rows = 12
    rows = [rng.uniform(-1.0, 1.0) for _ in range(n_rows)]
    running_sum = sum(rows)
    raw: List[float] = []
    for i in range(n_frames):
        idx = ((i + 1) & -(i + 1)).bit_length() - 1
        if idx < n_rows:
            running_sum -= rows[idx]
            new_val = rng.uniform(-1.0, 1.0)
            rows[idx] = new_val
            running_sum += new_val
        white = rng.uniform(-1.0, 1.0)
        raw.append((running_sum + white) / (n_rows + 1))

    rms = math.sqrt(sum(x * x for x in raw) / max(1, len(raw))) or 1.0
    scale = (target_rms * 32767.0) / rms
    fade = min(2400, n_frames // 10)
    out: List[int] = []
    for i, x in enumerate(raw):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i >= n_frames - fade:
            env = (n_frames - 1 - i) / fade
        sample = max(-32767, min(32767, int(round(x * scale * env))))
        out.append(sample)
    return out


def _generate_cc0_wav_bytes(asset_id: str) -> bytes:
    """Generate deterministic CC0 1.0 WAV starter assets locally (no external license ambiguity)."""
    sr = 48000
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        if asset_id == "cc0_room_tone_minus55dbfs":
            n_frames = sr * 2
            left = _generate_pink_noise_samples(n_frames, seed=20260101, target_rms=0.00178)
            right = _generate_pink_noise_samples(n_frames, seed=20260102, target_rms=0.00178)
            frames = bytearray()
            for l_s, r_s in zip(left, right):
                frames.extend(struct.pack("<hh", l_s, r_s))
            wf.writeframes(bytes(frames))
        elif asset_id == "cc0_ambient_pad_bgm":
            # Starter placeholder: 4s gentle Cmaj9 ambient pad (~ -18 dBFS) for M0/M1 ducking tests
            n_frames = sr * 4
            chord_freqs = (130.81, 196.00, 246.94, 293.66, 329.63)
            fade = int(sr * 0.35)
            frames = bytearray()
            for i in range(n_frames):
                t = i / sr
                env = 1.0
                if i < fade:
                    env = 0.5 * (1.0 - math.cos(math.pi * i / fade))
                elif i >= n_frames - fade:
                    env = 0.5 * (1.0 - math.cos(math.pi * (n_frames - 1 - i) / fade))
                lfo = 0.85 + 0.15 * math.sin(2 * math.pi * 0.25 * t)
                sig_l = sum(math.sin(2 * math.pi * f * t + idx * 0.4) for idx, f in enumerate(chord_freqs)) / len(chord_freqs)
                sig_r = sum(math.sin(2 * math.pi * (f * 1.0015) * t + idx * 0.7) for idx, f in enumerate(chord_freqs)) / len(chord_freqs)
                val_l = max(-32767, min(32767, int(round(3600 * env * lfo * sig_l))))
                val_r = max(-32767, min(32767, int(round(3600 * env * lfo * sig_r))))
                frames.extend(struct.pack("<hh", val_l, val_r))
            wf.writeframes(bytes(frames))
        else:
            # Starter placeholder: 0.12s crisp soft tick SFX
            n_frames = int(sr * 0.12)
            frames = bytearray()
            for i in range(n_frames):
                t = i / sr
                env = math.exp(-t * 42.0)
                val = int(round(4200 * env * (0.7 * math.sin(2 * math.pi * 880.0 * t) + 0.3 * math.sin(2 * math.pi * 1760.0 * t))))
                frames.extend(struct.pack("<hh", val, val))
            wf.writeframes(bytes(frames))
    return buf.getvalue()


def _fetch_http_bytes(url: str, *, timeout_s: float = 60.0) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid asset download URL: {url!r}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "KnowFlow-Studio-Setup/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _load_font_bytes(
    spec: CacheAssetSpec,
    *,
    font_source_dir: Optional[Path] = None,
    font_base_url: Optional[str] = None,
) -> bytes:
    if font_source_dir is not None:
        src = font_source_dir / spec.filename
        if not src.exists() and spec.filename == "OFL.txt":
            alt = font_source_dir / "LICENSE"
            if alt.exists():
                src = alt
        if not src.exists():
            raise FileNotFoundError(f"Missing font file in --font-source-dir: {src}")
        return src.read_bytes()
    if font_base_url:
        return _fetch_http_bytes(f"{font_base_url.rstrip('/')}/{spec.filename}")
    if spec.default_url:
        return _fetch_http_bytes(spec.default_url)
    raise RuntimeError(
        f"Cannot provision {spec.rel_path}: provide --font-source-dir <local_dir> or "
        "--font-base-url / KNOWFLOW_FONT_BASE_URL (Noto Sans CJK SC Regular + Bold + OFL.txt)."
    )


def run_setup(
    *,
    cache_dir: Optional[Path | str] = None,
    dry_run: bool = False,
    skip_render: bool = False,
    skip_fonts: bool = False,
    skip_audio: bool = False,
    force: bool = False,
    font_source_dir: Optional[Path | str] = None,
    font_base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Run `knowflow setup` and return structured status separating `command_ok` vs `cache_ready`."""
    root = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_CACHE_DIR
    resolved_font_dir = Path(font_source_dir).expanduser() if font_source_dir else None
    resolved_font_url = font_base_url or os.environ.get("KNOWFLOW_FONT_BASE_URL")
    skipped_steps = [
        name
        for name, skipped in (
            ("render", skip_render),
            ("fonts", skip_fonts),
            ("audio", skip_audio),
        )
        if skipped
    ]
    partial_check = bool(skipped_steps)

    plan: Dict[str, Any] = {
        "ok": True,
        "command_ok": True,
        "cache_ready": False,
        "partial_check": partial_check,
        "skipped_steps": skipped_steps,
        "cache_dir": str(root),
        "render_stack": ADR_001_RENDER_STACK,
        "render_stack_status": ADR_001_STATUS,
        "dry_run": dry_run,
        "actions": [],
        "errors": [],
    }

    if dry_run:
        if not skip_render:
            plan["actions"].append(
                f"[DRY-RUN] Install Playwright Chromium runtime (`python -m playwright install chromium`) per ADR-001 ({ADR_001_RENDER_STACK})"
            )
        if not skip_fonts:
            for spec in FONT_SPECS:
                src_desc = (
                    str(resolved_font_dir / spec.filename)
                    if resolved_font_dir
                    else (
                        f"{resolved_font_url.rstrip('/')}/{spec.filename}"
                        if resolved_font_url
                        else (spec.default_url or "<unset>")
                    )
                )
                sha_note = f"sha256={spec.expected_sha256[:12]}..." if spec.expected_sha256 else "sha256=unpinned"
                plan["actions"].append(f"[DRY-RUN] Provision {spec.rel_path} ({spec.license}, {sha_note}) <- {src_desc}")
        if not skip_audio:
            for spec in CC0_AUDIO_SPECS:
                tag = ", starter_placeholder" if spec.starter_placeholder else ""
                plan["actions"].append(f"[DRY-RUN] Provision {spec.rel_path} ({spec.license}{tag})")
        return plan

    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = loaded
        except Exception:
            existing_manifest = {}

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "render_stack": ADR_001_RENDER_STACK,
        "render_stack_status": ADR_001_STATUS,
        "fonts": existing_manifest.get("fonts", []),
        "audio": existing_manifest.get("audio", []),
    }

    if not skip_fonts:
        font_records: List[Dict[str, Any]] = []
        for spec in FONT_SPECS:
            dest = root / spec.rel_path
            try:
                if dest.exists() and not force:
                    digest = sha256_bytes(dest.read_bytes())
                    if spec.expected_sha256 and digest != spec.expected_sha256:
                        raise RuntimeError(
                            f"Existing {spec.rel_path} SHA-256 mismatch: expected {spec.expected_sha256}, got {digest}"
                        )
                    plan["actions"].append(f"SKIP existing {spec.rel_path} (sha256={digest[:12]})")
                else:
                    data = _load_font_bytes(
                        spec,
                        font_source_dir=resolved_font_dir,
                        font_base_url=resolved_font_url,
                    )
                    digest = sha256_bytes(data)
                    if spec.expected_sha256 and digest != spec.expected_sha256:
                        raise RuntimeError(
                            f"SHA-256 mismatch for {spec.rel_path}: expected {spec.expected_sha256}, got {digest}"
                        )
                    atomic_write_bytes(dest, data)
                    plan["actions"].append(f"INSTALLED {spec.rel_path} ({len(data)} bytes, sha256={digest[:12]})")
                font_records.append(
                    {
                        "asset_id": spec.asset_id,
                        "rel_path": spec.rel_path,
                        "license": spec.license,
                        "sha256": digest,
                    }
                )
            except Exception as exc:
                plan["errors"].append(f"FONT_ERROR ({spec.rel_path}): {exc}")
                plan["command_ok"] = False
        if font_records:
            manifest["fonts"] = font_records

    if not skip_audio:
        audio_records: List[Dict[str, Any]] = []
        for spec in CC0_AUDIO_SPECS:
            dest = root / spec.rel_path
            if dest.exists() and not force:
                digest = sha256_bytes(dest.read_bytes())
                plan["actions"].append(f"SKIP existing {spec.rel_path} (sha256={digest[:12]})")
            else:
                data = _generate_cc0_wav_bytes(spec.asset_id)
                digest = sha256_bytes(data)
                atomic_write_bytes(dest, data)
                plan["actions"].append(f"INSTALLED {spec.rel_path} ({len(data)} bytes, sha256={digest[:12]})")
            audio_records.append(
                {
                    "asset_id": spec.asset_id,
                    "rel_path": spec.rel_path,
                    "license": spec.license,
                    "sha256": digest,
                    "starter_placeholder": spec.starter_placeholder,
                }
            )
        manifest["audio"] = audio_records

    atomic_write_json(manifest_path, manifest)

    if not skip_render:
        proc = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (
                "RENDER_RUNTIME_ERROR: Playwright Chromium install failed; install optional extra via "
                "`pip install -e '.[render-playwright]' && python -m playwright install chromium` "
                "(or pass `--skip-render`)."
            )
            plan["errors"].append(err_msg)
            plan["command_ok"] = False
        else:
            plan["actions"].append("INSTALLED Playwright Chromium runtime.")

    integrity = verify_cache_integrity(root)
    plan["cache_integrity"] = {
        "fonts_ok": integrity.fonts_ok,
        "audio_ok": integrity.audio_ok,
        "missing_items": integrity.missing_items,
        "checksum_mismatches": integrity.checksum_mismatches,
        "partial_check": partial_check,
    }
    plan["cache_ready"] = bool(integrity.fonts_ok and integrity.audio_ok)
    plan["ok"] = bool(plan["command_ok"])
    return plan


def add_setup_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser("setup", help="Provision ~/.cache/knowflow/ fonts, CC0 audio & render runtime")
    p.add_argument("--cache-dir", type=str, default=None, help="Override cache dir (default: ~/.cache/knowflow)")
    p.add_argument("--dry-run", action="store_true", help="Print provisioning plan without downloading")
    p.add_argument("--skip-render", action="store_true", help="Skip Playwright Chromium runtime setup")
    p.add_argument("--skip-fonts", action="store_true", help="Skip Noto Sans CJK SC font provisioning")
    p.add_argument("--skip-audio", action="store_true", help="Skip CC0 BGM/SFX provisioning")
    p.add_argument("--font-source-dir", type=str, default=None, help="Local directory containing NotoSansCJKsc-Regular.otf, Bold.otf & OFL.txt")
    p.add_argument("--font-base-url", type=str, default=None, help="Mirror base URL for Noto Sans CJK SC fonts & OFL.txt")
    p.add_argument("--force", action="store_true", help="Overwrite existing cache files")
    p.set_defaults(func=_cmd_setup)


def _cmd_setup(args: argparse.Namespace) -> int:
    result = run_setup(
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
        skip_render=args.skip_render,
        skip_fonts=args.skip_fonts,
        skip_audio=args.skip_audio,
        force=args.force,
        font_source_dir=args.font_source_dir,
        font_base_url=args.font_base_url,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("command_ok", False) else 1
