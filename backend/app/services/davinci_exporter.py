"""Full DaVinci Resolve Non-Destructive Editable Master Package Exporter (₹0 local).

Generates a self-contained DaVinci Resolve project package for ANY video (both raw-footage EDL
pipelines AND Single Stitched A-Roll pipelines) so editors can tweak every single AI edit:
  - `<title>_DaVinci_Resolve.fcpxml` (multi-track FCPXML 1.10 with exact cuts, timing, audio gains & native titles)
  - `<title>_Subtitles.srt` (ready for DaVinci Resolve's dedicated Subtitle Track)
  - `01_Original_Footage/` (links directly to untouched original camera clips / stitched A-roll)
  - `02_B_Roll_AI_Images_Videos/` (every B-roll video, Omni AI Moving Video MP4, Comedy Meme & original AI PNGs!)
  - `03_Motion_Graphics_Alpha_MOV/` (every motion graphic, 3D object, AE full-screen slate, hook & CTA as its OWN
                                     standalone transparent-background Apple ProRes 4444 `.mov` with Alpha!)
  - `04_Audio_SFX_Music/` (every individual Foley SFX `.wav`, looped exact-length music `.wav`, and voice stem `.wav`)
  - `05_Color_LUTs/` (industry-standard 33x33x33 `.cube` 3D LUT mathematically sampled from the active AI color grade!)
  - `README_HOW_TO_OPEN_IN_RESOLVE.txt` + `package_manifest.json`
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.color_palettes import active_studio_palette_context
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.core.render_primitives import EffectRenderContext
from app.schemas.composition import CompositionDocument, CompositionEvent
from app.schemas.edl import MasterCutEDL
from app.schemas.transcript import TranscriptDocument
from app.schemas.visual_analysis import VisualAnalysisDocument
from app.services.audio_mixer import ensure_starter_sfx_library
from app.services.effect_registry import EffectRegistry
from app.services.fcpxml_exporter import build_fcpxml_timeline, build_srt_subtitles

ProgressFn = Callable[[float, str], None]


def _safe_slug(name: str, fallback: str = "video") -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name or "").strip()).strip("_")
    return (clean or fallback)[:52]


def generate_cube_lut_from_grader(
    out_cube_path: Path,
    *,
    title: str,
    grade_fn: Callable[[np.ndarray], np.ndarray],
    size: int = 33,
) -> Path:
    """Mathematically sample any BGR frame color-grade function into a standard DaVinci Resolve `.cube` 3D LUT."""
    out_cube_path.parent.mkdir(parents=True, exist_ok=True)
    # Build standard `.cube` lattice: R varies fastest, then G, then B (values 0..1)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b_vals, g_vals, r_vals = np.meshgrid(grid, grid, grid, indexing="ij")
    # Order: (B, G, R) flattened -> R is fastest axis!
    bgr_u8 = np.stack([b_vals, g_vals, r_vals], axis=-1).reshape(size, size * size, 3)
    bgr_u8 = np.clip(np.round(bgr_u8 * 255.0), 0, 255).astype(np.uint8)

    graded_bgr = grade_fn(bgr_u8)
    graded_rgb = np.clip(graded_bgr[:, :, ::-1].astype(np.float32) / 255.0, 0.0, 1.0).reshape(-1, 3)

    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
        "",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in graded_rgb)
    out_cube_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_cube_path


def export_studio_color_luts(
    lut_dir: Path,
    *,
    visual_style_mode: str = "ai_all_combined",
) -> tuple[str, list[Path]]:
    """Export the exact active studio color grade + alternate studio looks as DaVinci Resolve `.cube` 3D LUTs."""
    from app.core.agency_styles import apply_agency_color_grade
    from app.core.gym_styles import apply_gym_teal_grade
    from app.core.vlog_styles import apply_vlog_warm_film_grade

    lut_dir.mkdir(parents=True, exist_ok=True)
    mode = (visual_style_mode or "ai_all_combined").strip().lower()
    if mode == "gym_hype":
        active_fname = "01_ACTIVE_Gym_Teal_Contrast.cube"
    elif mode == "vlog_cinematic":
        active_fname = "01_ACTIVE_Vlog_Warm_Film.cube"
    else:
        active_fname = "01_ACTIVE_Agency_Warm_Studio.cube"

    specs: list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = [
        (
            active_fname if mode not in ("gym_hype", "vlog_cinematic") else "02_ALT_Agency_Warm_Studio.cube",
            "AI Studio - Agency Warm Commercial",
            lambda img: apply_agency_color_grade(img, strength=0.76),
        ),
        (
            active_fname if mode == "vlog_cinematic" else "03_ALT_Vlog_Warm_Film.cube",
            "AI Studio - Vlog Warm Film",
            lambda img: apply_vlog_warm_film_grade(img, warm=0.72, sat=1.18),
        ),
        (
            active_fname if mode == "gym_hype" else "04_ALT_Gym_Teal_Contrast.cube",
            "AI Studio - Gym Teal Contrast",
            lambda img: apply_gym_teal_grade(img),
        ),
    ]
    created: list[Path] = []
    for fname, title, fn in specs:
        created.append(generate_cube_lut_from_grader(lut_dir / fname, title=title, grade_fn=fn, size=33))
    return active_fname, created


def _loop_or_trim_wav(src_wav: Path, dst_wav: Path, duration_sec: float) -> Path:
    """Create a clean 48kHz stereo WAV trimmed/looped to exact timeline duration for DaVinci Resolve."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(duration_sec))
    run_ffmpeg(
        [
            "-y",
            "-stream_loop",
            "-1",
            "-i",
            str(src_wav),
            "-t",
            f"{dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ],
        timeout=120,
    )
    return dst_wav


def _extract_dialogue_wav(a_roll_path: Path, dst_wav: Path) -> Path | None:
    """Extract clean 48kHz stereo WAV dialogue stem from the rendered/enhanced A-roll."""
    try:
        info = probe_media(a_roll_path)
        if not info.has_audio:
            return None
        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(a_roll_path),
                "-vn",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ],
            timeout=120,
        )
        return dst_wav if dst_wav.is_file() and dst_wav.stat().st_size > 256 else None
    except Exception:  # noqa: BLE001
        return None


def _render_single_event_alpha_mov(
    ev: CompositionEvent,
    mod: Any,
    out_mov: Path,
    *,
    width: int,
    height: int,
    fps: int,
    context: EffectRenderContext,
    sample_bgr: np.ndarray,
    a_roll_path: Path | None = None,
) -> Path | None:
    """Render ONE individual AI graphic/object/AE slate into a transparent Apple ProRes 4444 `.mov` (Alpha)."""
    dur = max(0.25, float(ev.end_sec - ev.start_sec))
    n_frames = max(2, int(round(dur * fps)))
    out_mov.parent.mkdir(parents=True, exist_ok=True)

    is_overlay_rgba = hasattr(mod, "draw_overlay_rgba")
    is_apply_frame = hasattr(mod, "apply_frame")
    if not is_overlay_rgba and not is_apply_frame:
        return None

    # For apply_frame skills that composite over the speaker (like behind-head or split_broll_header),
    # capture real source frames if available; for full-screen AE slates/outros, neutral canvas works cleanly.
    cap = None
    is_split_hook = ev.effect_id == "split_broll_header"
    is_hud_flow = (
        ev.effect_id == "ae_signal_flow_diagram"
        and str((ev.parameters or {}).get("layout", "hud_overlay")).strip().lower() != "fullscreen"
    )
    needs_source_video = (
        is_apply_frame and not ev.effect_id.startswith("ae_") and ev.effect_id != "ag_branded_outro_card"
    )
    if needs_source_video and a_roll_path is not None and a_roll_path.is_file():
        cap = cv2.VideoCapture(str(a_roll_path))
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, ev.start_sec * 1000.0))

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "prores_ks",
        "-profile:v",
        "4444",
        "-vendor",
        "apl0",
        "-bits_per_mb",
        "4000",
        "-pix_fmt",
        "yuva444p10le",
        "-alpha_bits",
        "8",
        str(out_mov),
    ]

    import threading

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    _err_chunks: list[bytes] = []

    def _drain_dv_err(pipe_err=proc.stderr, bucket=_err_chunks) -> None:
        if pipe_err is None:
            return
        try:
            while True:
                ch = pipe_err.read(4096)
                if not ch:
                    break
                bucket.append(ch)
        except Exception:  # noqa: BLE001
            pass

    _err_t = threading.Thread(target=_drain_dv_err, daemon=True)
    _err_t.start()
    y_nudge_norm = float(ev.parameters.get("_qa_y_nudge_norm") or 0.0)
    force_scrim = bool(ev.parameters.get("_qa_force_dark_scrim"))
    base_frame_idx = int(round(ev.start_sec * fps))

    try:
        for i in range(n_frames):
            prog = i / float(max(1, n_frames - 1))
            fidx = base_frame_idx + i
            cur_bgr = sample_bgr
            if cap is not None and cap.isOpened():
                ok, rf = cap.read()
                if ok and rf is not None:
                    cur_bgr = (
                        cv2.resize(rf, (width, height), interpolation=cv2.INTER_AREA)
                        if (rf.shape[1] != width or rf.shape[0] != height)
                        else rf
                    )
            context.current_frame_bgr = cur_bgr

            if is_overlay_rgba:
                ev_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                try:
                    mod.draw_overlay_rgba(ev_layer, prog, fidx, ev, context)
                except Exception:  # noqa: BLE001
                    ev_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                if abs(y_nudge_norm) > 0.005:
                    dy_px = int(round(y_nudge_norm * height))
                    shifted = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                    if 0 <= dy_px < height:
                        shifted.alpha_composite(ev_layer, dest=(0, dy_px), source=(0, 0))
                    elif dy_px < 0 and (-dy_px) < height:
                        shifted.alpha_composite(ev_layer, dest=(0, 0), source=(0, -dy_px))
                    ev_layer = shifted
                if force_scrim:
                    bbox = ev_layer.getbbox()
                    if bbox:
                        pad = max(10, int(min(width, height) * 0.016))
                        sx0 = max(4, bbox[0] - pad)
                        sy0 = max(4, bbox[1] - pad)
                        sx1 = min(width - 4, bbox[2] + pad)
                        sy1 = min(height - 4, bbox[3] + pad)
                        scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                        ImageDraw.Draw(scrim, "RGBA").rounded_rectangle(
                            (sx0, sy0, sx1, sy1),
                            radius=max(10, pad),
                            fill=(12, 16, 28, 198),
                            outline=(255, 255, 255, 55),
                            width=1,
                        )
                        scrim.alpha_composite(ev_layer)
                        ev_layer = scrim
                rgba = np.asarray(ev_layer, dtype=np.uint8)
            else:
                try:
                    out_bgr = mod.apply_frame(cur_bgr.copy(), prog, fidx, ev, context)
                except Exception:  # noqa: BLE001
                    out_bgr = cur_bgr
                if out_bgr is None or out_bgr.shape[:2] != (height, width):
                    out_bgr = cur_bgr
                rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
                if is_split_hook or is_hud_flow:
                    # Keep ONLY the animated HUD / top banner opaque; transparent alpha everywhere else!
                    alpha = np.zeros((height, width), dtype=np.uint8)
                    diff = np.max(np.abs(out_bgr.astype(np.int16) - cur_bgr.astype(np.int16)), axis=2)
                    alpha[diff > 4] = 255
                    if is_split_hook:
                        alpha[: int(height * 0.36), :] = 255
                else:
                    alpha = np.full((height, width), 255, dtype=np.uint8)
                rgba = np.dstack([rgb, alpha]).astype(np.uint8)

            proc.stdin.write(rgba.tobytes())
    except Exception:  # noqa: BLE001
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        proc.kill()
        proc.wait()
        return None
    finally:
        if cap is not None:
            cap.release()

    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.flush()
            proc.stdin.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    finally:
        _err_t.join(timeout=5.0)
    if proc.returncode != 0 or not out_mov.is_file() or out_mov.stat().st_size < 1024:
        return None
    return out_mov


def _find_matching_ai_source_image(
    broll_mp4: Path, broll_folder: Path | None, working_folder: Path | None
) -> Path | None:
    """Locate the original high-res PNG behind an AI-generated 2.5D Ken Burns MP4 so editors get the raw image too."""
    # Check sibling .png next to cached mp4 (e.g. ai_broll_<hash>.png)
    stem = broll_mp4.stem
    m_hash = re.search(r"([a-f0-9]{8,12})", stem)
    candidates_dirs: list[Path] = [broll_mp4.parent]
    for base in (broll_folder, working_folder):
        if base is not None:
            img_lib = Path(base) / "AI_Generated_Images"
            if img_lib.is_dir():
                candidates_dirs.append(img_lib)
    for d in candidates_dirs:
        if m_hash:
            hx = m_hash.group(1)
            for p in d.glob(f"*{hx}*.png"):
                if p.is_file():
                    return p
        direct = d / f"{stem}.png"
        if direct.is_file():
            return direct
    return None


def export_davinci_resolve_package(
    *,
    package_dir: Path,
    project_name: str,
    edl: MasterCutEDL | None,
    composition: CompositionDocument | None,
    asset_paths: dict[str, Path],
    a_roll_path: Path | None = None,
    original_a_roll_path: Path | None = None,
    stitched_transcript: TranscriptDocument | None = None,
    visual_analysis: VisualAnalysisDocument | None = None,
    registry: EffectRegistry | None = None,
    subtitles_enabled: bool = True,
    subtitle_mode: str = "english_clause",
    broll_folder: Path | None = None,
    working_folder: Path | None = None,
    render_alpha_overlays: bool = True,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Build a complete self-contained DaVinci Resolve editable project folder (₹0 local)."""
    progress = on_progress or (lambda _p, _m: None)
    package_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_slug(project_name, "AI_Video")

    dir_broll = package_dir / "02_B_Roll_AI_Images_Videos"
    dir_overlays = package_dir / "03_Motion_Graphics_Alpha_MOV"
    dir_audio = package_dir / "04_Audio_SFX_Music"
    dir_luts = package_dir / "05_Color_LUTs"
    for d in (dir_broll, dir_overlays, dir_audio, dir_luts):
        d.mkdir(parents=True, exist_ok=True)

    # Pick the clean ungraded source for V1 (original footage in Single Stitched A-Roll or raw EDL assets!)
    eff_a_roll = original_a_roll_path if (original_a_roll_path and original_a_roll_path.is_file()) else a_roll_path
    render_ref_a_roll = a_roll_path if (a_roll_path and a_roll_path.is_file()) else eff_a_roll

    # Keep exported ProRes 4444 overlays 100% identical to the rendered MP4 via the same render-time matting guard
    if (
        composition is not None
        and registry is not None
        and render_ref_a_roll is not None
        and render_ref_a_roll.is_file()
    ):
        from app.services.render_engine import _apply_render_time_matting_safety_guard

        composition = _apply_render_time_matting_safety_guard(
            composition,
            render_ref_a_roll,
            registry,
            visual_analysis,
            stitched_transcript=stitched_transcript,
        )

    fps = int((composition.fps if composition else None) or (edl.fps if edl else 30) or 30)
    width = int(
        (composition.resolution.width if composition else None) or (edl.resolution.width if edl else 1080) or 1080
    )
    height = int(
        (composition.resolution.height if composition else None) or (edl.resolution.height if edl else 1920) or 1920
    )
    total_dur = 0.0
    if edl and edl.total_duration_sec:
        total_dur = float(edl.total_duration_sec)
    elif render_ref_a_roll is not None and render_ref_a_roll.is_file():
        total_dur = float(probe_media(render_ref_a_roll).duration_sec or 0.0)
    if total_dur <= 0.1 and composition and composition.events:
        total_dur = max(float(e.end_sec) for e in composition.events)
    if total_dur <= 0.1:
        total_dur = 30.0

    # 1. Export Color Grading `.cube` 3D LUTs (05_Color_LUTs/)
    progress(0.10, "Exporting DaVinci Resolve 3D .cube Color LUTs...")
    ad_style = composition.adaptive_style if (composition and isinstance(composition.adaptive_style, dict)) else {}
    v_mode = str(ad_style.get("visual_style_mode") or "ai_all_combined")
    active_lut_name, lut_files = export_studio_color_luts(dir_luts, visual_style_mode=v_mode)

    # 2. Collect & copy B-Roll videos, AI Moving Videos (Omni MP4), Comedy Memes & original high-res AI PNGs
    progress(0.22, "Collecting B-roll, AI images & AI moving videos...")
    broll_overrides: dict[str, Path] = {}
    ai_images_copied: list[str] = []
    if composition:
        for idx_b, ev in enumerate(sorted(composition.events, key=lambda e: e.start_sec), start=1):
            if ev.track != "b_roll":
                continue
            raw_mp = ev.parameters.get("media_path") or ev.parameters.get("resolved_path")
            if not raw_mp:
                continue
            src_mp = Path(str(raw_mp))
            if not src_mp.is_file():
                continue
            dst_name = f"{idx_b:02d}_{_safe_slug(src_mp.stem)}{src_mp.suffix.lower() or '.mp4'}"
            dst_mp = dir_broll / dst_name
            if not dst_mp.is_file():
                shutil.copy2(src_mp, dst_mp)
            broll_overrides[ev.event_id] = dst_mp

            # Also copy the original high-res AI PNG image if this B-roll came from an AI image!
            src_png = _find_matching_ai_source_image(src_mp, broll_folder, working_folder)
            if src_png is not None and src_png.is_file():
                png_dst = dir_broll / f"{idx_b:02d}_AI_IMAGE_{_safe_slug(src_png.stem)}.png"
                if not png_dst.is_file():
                    shutil.copy2(src_png, png_dst)
                ai_images_copied.append(png_dst.name)

    # 3. Collect Audio: SFX WAVs, looped Music Bed WAV, and AI-Enhanced Dialogue Stem WAV
    progress(0.35, "Exporting SFX, music bed & dialogue audio stems...")
    sfx_map: dict[str, Path] = {}
    music_wav_dst: Path | None = None
    enhanced_voice_dst: Path | None = None
    if composition and composition.audio_mix:
        catalog = ensure_starter_sfx_library()
        for sfx_ev in composition.audio_mix.sfx_events:
            src_sfx = catalog.get(sfx_ev.sfx_id)
            if src_sfx and src_sfx.is_file():
                dst_sfx = dir_audio / f"SFX_{sfx_ev.sfx_id}.wav"
                if not dst_sfx.is_file():
                    shutil.copy2(src_sfx, dst_sfx)
                sfx_map[sfx_ev.sfx_id] = dst_sfx
        m_id = composition.audio_mix.music_track_id
        src_music = catalog.get(m_id) if m_id else None
        if src_music and src_music.is_file():
            music_wav_dst = _loop_or_trim_wav(src_music, dir_audio / f"MUSIC_{m_id}.wav", total_dur)

    if render_ref_a_roll is not None and render_ref_a_roll.is_file():
        enhanced_voice_dst = _extract_dialogue_wav(render_ref_a_roll, dir_audio / "VOICE_Enhanced_Dialogue_Stem.wav")

    # 4. Render every individual Motion Graphic, 3D Object, AE Slate, Hook & Follow CTA as transparent ProRes 4444 .mov
    overlay_clips: dict[str, Path] = {}
    if render_alpha_overlays and composition and registry is not None:
        overlay_events = [
            ev
            for ev in sorted(composition.events, key=lambda e: e.start_sec)
            if ev.track in ("motion_graphics", "3d_objects", "typography", "behind_subject")
            or ev.effect_id == "split_broll_header"
        ]
        if overlay_events:
            sample_bgr = np.full((height, width, 3), 24, dtype=np.uint8)
            if render_ref_a_roll is not None and render_ref_a_roll.is_file():
                cap0 = cv2.VideoCapture(str(render_ref_a_roll))
                if cap0.isOpened():
                    ok0, f0 = cap0.read()
                    if ok0 and f0 is not None:
                        sample_bgr = cv2.resize(f0, (width, height), interpolation=cv2.INTER_AREA)
                    cap0.release()

            ctx = EffectRenderContext(
                width=width,
                height=height,
                fps=float(fps),
                duration_sec=total_dur,
                visual_analysis=visual_analysis,
                stitched_transcript=stitched_transcript,
                adaptive_style=ad_style,
            )
            palette_id = str(ad_style.get("color_palette_id") or "")
            with active_studio_palette_context(palette_id or None):
                total_ov = len(overlay_events)
                for idx_ov, ev in enumerate(overlay_events, start=1):
                    progress(
                        round(0.40 + 0.45 * (idx_ov / float(max(1, total_ov))), 3),
                        f"Rendering transparent ProRes 4444 layer ({idx_ov}/{total_ov}): {ev.effect_id}...",
                    )
                    mod = registry.load_python_renderer(ev.effect_id)
                    if mod is None:
                        continue
                    mov_name = f"{idx_ov:02d}_{_safe_slug(ev.event_id)}_{_safe_slug(ev.effect_id)}.mov"
                    mov_path = _render_single_event_alpha_mov(
                        ev,
                        mod,
                        dir_overlays / mov_name,
                        width=width,
                        height=height,
                        fps=fps,
                        context=ctx,
                        sample_bgr=sample_bgr,
                        a_roll_path=render_ref_a_roll,
                    )
                    if mov_path is not None:
                        overlay_clips[ev.event_id] = mov_path

    # 5. Export `.srt` Subtitles + Multi-Track FCPXML 1.10 Timeline
    progress(0.90, "Writing DaVinci Resolve FCPXML 1.10 timeline & SRT subtitles...")
    srt_path = package_dir / f"{slug}_Subtitles.srt"
    srt_text = build_srt_subtitles(stitched_transcript, subtitle_mode=subtitle_mode) if subtitles_enabled else ""
    if srt_text.strip():
        srt_path.write_text(srt_text, encoding="utf-8")

    fcpxml_path = package_dir / f"{slug}_DaVinci_Resolve.fcpxml"
    xml_str = build_fcpxml_timeline(
        project_name=project_name,
        edl=edl,
        composition=composition,
        asset_paths=asset_paths,
        a_roll_path=eff_a_roll,
        stitched_transcript=stitched_transcript,
        subtitle_mode=subtitle_mode,
        overlay_clips_by_event_id=overlay_clips,
        broll_path_overrides=broll_overrides,
        sfx_files_by_id=sfx_map,
        music_file_path=music_wav_dst,
        enhanced_dialogue_wav=enhanced_voice_dst,
        include_native_titles=bool(subtitles_enabled),
        active_lut_name=active_lut_name,
        total_duration_override=total_dur,
    )
    fcpxml_path.write_text(xml_str, encoding="utf-8")

    # 6. Write quick editor README + JSON manifest
    readme_text = (
        f"DaVinci Resolve Non-Destructive Editable Package — {project_name}\n"
        "====================================================================\n\n"
        "HOW TO OPEN & EDIT EVERYTHING IN DAVINCI RESOLVE (3 STEPS):\n"
        f"1. Open DaVinci Resolve -> File -> Import -> Timeline -> select:\n"
        f"     {fcpxml_path.name}\n"
        "   All tracks will load automatically in exact sync:\n"
        "     - V1: Original Footage cuts (ungraded, full resolution)\n"
        "     - V2: B-Roll, AI Moving Videos (Omni 1.2 MP4) & Comedy Memes\n"
        "     - V3/V4: Individual Transparent ProRes 4444 Motion Graphics, 3D Objects, AE Cards & CTA\n"
        "     - V5: Native Editable Text Subtitles (double-click any subtitle to edit words/font/color)\n"
        "     - A1: Original Dialogue Audio\n"
        "     - A2: Individual Foley Sound Effects (.wav) with exact dB gain\n"
        "     - A3: Background Music Bed (.wav)\n"
        "     - A4: AI-Enhanced Voice Stem (.wav, muted by default — unmute to use instead of raw mic)\n\n"
        f"2. (Optional Subtitle Track) Drag {srt_path.name} into Resolve's Media Pool & drop onto Subtitle Track\n"
        "   if you prefer Resolve's native Subtitle Track styling over V5 Text Titles.\n\n"
        f"3. (Apply AI Color Grade LUT) Open the Color Page -> right-click V1 clips -> LUTs -> apply:\n"
        f"     05_Color_LUTs/{active_lut_name}\n"
        "   You can dial Key Output Gain (0–100%) or swap to any alternate .cube LUT in 05_Color_LUTs/.\n\n"
        "Original high-res AI PNG images (if generated) are also saved in 02_B_Roll_AI_Images_Videos/.\n"
    )
    readme_path = package_dir / "README_HOW_TO_OPEN_IN_RESOLVE.txt"
    readme_path.write_text(readme_text, encoding="utf-8")

    manifest = {
        "project_name": project_name,
        "package_dir": str(package_dir),
        "fcpxml_path": str(fcpxml_path),
        "srt_path": str(srt_path) if srt_path.is_file() else None,
        "readme_path": str(readme_path),
        "resolution": {"width": width, "height": height, "fps": fps},
        "duration_sec": round(total_dur, 2),
        "active_lut": str(dir_luts / active_lut_name),
        "luts_count": len(lut_files),
        "broll_clips_count": len(broll_overrides),
        "ai_images_count": len(ai_images_copied),
        "alpha_overlay_clips_count": len(overlay_clips),
        "sfx_files_count": len(sfx_map),
        "has_music_bed": music_wav_dst is not None,
        "has_enhanced_voice_stem": enhanced_voice_dst is not None,
    }
    (package_dir / "package_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    progress(1.0, f"DaVinci Resolve editable package ready: {package_dir.name}")
    return manifest


def zip_davinci_package(package_dir: Path, zip_path: Path) -> Path:
    """Bundle a DaVinci Resolve editable package directory into a downloadable `.zip` archive."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for file_p in sorted(package_dir.rglob("*")):
            if file_p.is_file():
                rel = file_p.relative_to(package_dir.parent)
                zf.write(file_p, arcname=str(rel))
    return zip_path
