"""Auto-generated sample preview GIF renderer (`effects_registry/<id>/preview.gif`) for all 98+ plugins & new skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.render_primitives import EffectRenderContext, alpha_composite_bgr_over_rgba, load_font
from app.schemas.composition import CompositionEvent, EventPosition
from app.services.effect_registry import EffectRegistry, get_effect_registry


def _sample_params_for_manifest(manifest: Any) -> dict[str, Any]:
    params: dict[str, Any] = {}
    props = (getattr(manifest, "parameters_schema", None) or {}).get("properties", {})
    for pname, pspec in props.items():
        if not isinstance(pspec, dict):
            continue
        if pspec.get("default") is not None:
            params[pname] = pspec["default"]
            continue
        ptype = str(pspec.get("type") or "string").lower()
        enum_vals = pspec.get("enum")
        if enum_vals:
            params[pname] = enum_vals[0]
        elif ptype == "string":
            low = pname.lower()
            if "color" in low or "hex" in low:
                params[pname] = "#10b981"
            elif "title" in low or "headline" in low:
                params[pname] = "3X GROWTH"
            elif "sub" in low or "label" in low:
                params[pname] = "KEY INSIGHT"
            elif "value" in low or "num" in low or "stat" in low:
                params[pname] = "92%"
            elif "items" in low or "list" in low:
                params[pname] = "Fast|Clean|Smart"
            else:
                params[pname] = manifest.name[:18]
        elif ptype in ("number", "integer"):
            lo = pspec.get("minimum", 0.0)
            hi = pspec.get("maximum", 100.0)
            val = round((float(lo) + float(hi)) * 0.5, 2)
            params[pname] = int(val) if ptype == "integer" else val
        elif ptype == "boolean":
            params[pname] = True
        elif ptype == "array":
            params[pname] = ["Hook", "Proof", "Action"]
    return params


def _make_studio_backdrop_bgr(width: int, height: int) -> np.ndarray:
    """Create a sleek dark-slate subtle studio preview backdrop so transparent overlays pop clearly."""
    y_grad = np.linspace(18, 34, height, dtype=np.uint8)[:, None]
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(y_grad + 18, 0, 255)  # B
    bg[:, :, 1] = np.clip(y_grad + 4, 0, 255)  # G
    bg[:, :, 2] = y_grad  # R
    for gx in range(0, width, 24):
        bg[:, gx : gx + 1] = np.clip(bg[:, gx : gx + 1].astype(np.int16) + 10, 0, 255).astype(np.uint8)
    for gy in range(0, height, 24):
        bg[gy : gy + 1, :] = np.clip(bg[gy : gy + 1, :].astype(np.int16) + 10, 0, 255).astype(np.uint8)
    # Soft simulated subject silhouette in background center for visual context
    cv2.circle(bg, (width // 2, int(height * 0.38)), int(height * 0.14), (48, 42, 40), -1)
    cv2.ellipse(
        bg,
        (width // 2, int(height * 0.78)),
        (int(width * 0.22), int(height * 0.26)),
        0,
        0,
        360,
        (44, 38, 36),
        -1,
    )
    return bg


def ensure_plugin_preview_gif(
    effect_id: str,
    *,
    registry: EffectRegistry | None = None,
    force_refresh: bool = False,
    width: int = 320,
    height: int = 180,
    num_frames: int = 16,
) -> Path | None:
    """Render and cache a crisp looping `preview.gif` inside `effects_registry/<effect_id>/` ($0 local)."""
    reg_inst = registry or get_effect_registry()
    plugin = reg_inst.get(effect_id)
    if plugin is None:
        return None

    gif_path = plugin.directory / "preview.gif"
    if gif_path.is_file() and gif_path.stat().st_size > 256 and not force_refresh:
        return gif_path

    manifest = plugin.manifest
    mod = reg_inst.load_python_renderer(effect_id)
    sample_params = _sample_params_for_manifest(manifest)
    sample_ev = CompositionEvent(
        event_id=f"preview_{effect_id}",
        effect_id=effect_id,
        track=manifest.default_track,
        start_sec=0.0,
        end_sec=1.6,
        position=EventPosition(anchor="center", x_norm=0.5, y_norm=0.5, scale=1.0),
        parameters=sample_params,
    )

    base_bgr = _make_studio_backdrop_bgr(width, height)
    ctx = EffectRenderContext(width=width, height=height, fps=12.0, duration_sec=1.6)
    pil_frames: list[Image.Image] = []

    try:
        for f_idx in range(num_frames):
            prog = f_idx / float(max(1, num_frames - 1))
            frame_bgr = base_bgr.copy()
            ctx.current_frame_bgr = frame_bgr
            rendered_ok = False

            if mod is not None:
                try:
                    if hasattr(mod, "apply_frame"):
                        out_f = mod.apply_frame(frame_bgr, prog, f_idx, sample_ev, ctx)
                        if out_f is not None:
                            frame_bgr = out_f
                            rendered_ok = True
                    elif hasattr(mod, "draw_overlay_rgba"):
                        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                        mod.draw_overlay_rgba(canvas, prog, f_idx, sample_ev, ctx)
                        frame_bgr = alpha_composite_bgr_over_rgba(frame_bgr, canvas)
                        rendered_ok = True
                except Exception:  # noqa: BLE001
                    rendered_ok = False

            if not rendered_ok:
                # Crisp animated fallback card showing plugin name & motion progress bar
                canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                draw = ImageDraw.Draw(canvas)
                y_off = int((1.0 - min(1.0, prog * 2.5)) * 18)
                draw.rounded_rectangle(
                    (28, 52 + y_off, width - 28, height - 48 + y_off),
                    radius=14,
                    fill=(30, 41, 59, 230),
                    outline=(99, 102, 241, 255),
                    width=2,
                )
                font_lg = load_font(15, bold=True)
                font_sm = load_font(11, bold=False)
                draw.text((42, 68 + y_off), manifest.name[:24], fill=(248, 250, 252, 255), font=font_lg)
                draw.text((42, 94 + y_off), manifest.category.upper(), fill=(52, 211, 153, 255), font=font_sm)
                bar_w = int((width - 84) * prog)
                draw.rounded_rectangle(
                    (42, 114 + y_off, 42 + max(8, bar_w), 120 + y_off),
                    radius=3,
                    fill=(99, 102, 241, 255),
                )
                frame_bgr = alpha_composite_bgr_over_rgba(frame_bgr, canvas)

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=96))
    finally:
        ctx.close()

    if not pil_frames:
        return None
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=95,
        loop=0,
        optimize=True,
    )
    return gif_path if gif_path.is_file() else None


def generate_all_plugin_preview_gifs(
    *,
    registry: EffectRegistry | None = None,
    force_refresh: bool = False,
) -> dict[str, int]:
    reg_inst = registry or get_effect_registry()
    generated = 0
    failed = 0
    for manifest in reg_inst.list_effects():
        res = ensure_plugin_preview_gif(manifest.id, registry=reg_inst, force_refresh=force_refresh)
        if res is not None:
            generated += 1
        else:
            failed += 1
    return {"generated": generated, "failed": failed}
