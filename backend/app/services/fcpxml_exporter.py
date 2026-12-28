"""1-Click Timeline Exporter: Standard FCPXML 1.10 (DaVinci Resolve / Premiere Pro) + Broadcast `.srt` (₹0 local)."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote
from xml.etree.ElementTree import Element, SubElement, tostring

from app.core.caption_curator import build_english_subtitle_pages, build_spoken_phonetic_subtitle_pages
from app.core.ffmpeg_utils import probe_media
from app.schemas.composition import CompositionDocument
from app.schemas.edl import MasterCutEDL
from app.schemas.transcript import TranscriptDocument


def _fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    hrs = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    mins = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def build_srt_subtitles(
    stitched_transcript: TranscriptDocument | None,
    *,
    subtitle_mode: str = "english_clause",
) -> str:
    """Export clean broadcast 3–7 word `.srt` subtitles aligned with the stitched Short timeline."""
    if stitched_transcript is None:
        return ""
    pages = (
        build_spoken_phonetic_subtitle_pages(stitched_transcript, min_words=3, max_words=7)
        if subtitle_mode == "spoken_phonetic"
        else build_english_subtitle_pages(stitched_transcript, min_words=3, max_words=7)
    )
    blocks: list[str] = []
    for idx, pg in enumerate(pages, start=1):
        txt = " ".join(str(w.get("text", "")).strip() for w in pg.get("words", [])).strip()
        if not txt:
            continue
        st = float(pg.get("start_sec", 0.0))
        en = max(st + 0.25, float(pg.get("end_sec", st + 1.0)))
        blocks.append(f"{idx}\n{_fmt_srt_ts(st)} --> {_fmt_srt_ts(en)}\n{txt}\n")
    return "\n".join(blocks).strip() + ("\n" if blocks else "")


def _rat(sec: float, fps: int) -> str:
    frames = max(0, int(round(sec * fps)))
    return f"{frames}/{fps}s"


def _file_uri(path: Path) -> str:
    posix = path.resolve().as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix
    return "file://" + quote(posix, safe="/:")


def _probe_duration_safe(path: Path, fallback: float) -> float:
    try:
        if path.is_file() and path.stat().st_size > 256:
            info = probe_media(path)
            if info.duration_sec and info.duration_sec > 0.05:
                return float(info.duration_sec)
    except Exception:  # noqa: BLE001
        pass
    return max(0.25, float(fallback))


def _hex_to_fcpxml_rgba(hex_color: str) -> str:
    s = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(s) == 6:
        try:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return f"{r:.3f} {g:.3f} {b:.3f} 1"
        except ValueError:
            pass
    return "1 1 1 1"


def build_fcpxml_timeline(
    *,
    project_name: str,
    edl: MasterCutEDL | None,
    composition: CompositionDocument | None,
    asset_paths: dict[str, Path],
    a_roll_path: Path | None = None,
    stitched_transcript: TranscriptDocument | None = None,
    subtitle_mode: str = "english_clause",
    overlay_clips_by_event_id: dict[str, Path] | None = None,
    broll_path_overrides: dict[str, Path] | None = None,
    sfx_files_by_id: dict[str, Path] | None = None,
    music_file_path: Path | None = None,
    enhanced_dialogue_wav: Path | None = None,
    include_native_titles: bool = True,
    active_lut_name: str | None = None,
    total_duration_override: float | None = None,
) -> str:
    """Generate multi-track FCPXML 1.10 importable into DaVinci Resolve, Premiere Pro & Final Cut Pro (₹0 local).

    Track layout in DaVinci Resolve:
      - V1 (Spine): Original A-roll footage cuts (with speed_ratio timeMap) or Single Stitched A-roll
      - V2 (lane 1): B-Roll, AI Moving Videos (Omni 1.2 MP4), AI Images & Comedy Memes
      - V3 (lane 2) / V4 (lane 3): Standalone transparent ProRes 4444 `.mov` Motion Graphics, 3D Objects,
                                   AE Full-Screen Slates, Hook Banner & Follow CTA
      - V5 (lane 4): Editable Native DaVinci Resolve `<title>` subtitles (plus `.srt` sidecar!)
      - A1 (Spine): Original footage dialogue audio
      - A2 (lane -1) / A5 (lane -4): Individual Foley SFX `.wav` cues at exact timestamps & dB gain
      - A3 (lane -2): Background music `.wav` bed at configured gain
      - A4 (lane -3): Optional AI-enhanced dialogue `.wav` stem (muted by default for A/B toggle)
    """
    fps = int((composition.fps if composition else None) or (edl.fps if edl else 30) or 30)
    width = int(
        (composition.resolution.width if composition else None) or (edl.resolution.width if edl else 1080) or 1080
    )
    height = int(
        (composition.resolution.height if composition else None) or (edl.resolution.height if edl else 1920) or 1920
    )

    root = Element("fcpxml", version="1.10")
    resources = SubElement(root, "resources")
    SubElement(
        resources,
        "format",
        id="r1",
        name=f"FFVideoFormat{width}x{height}p{fps}",
        frameDuration=f"1/{fps}s",
        width=str(width),
        height=str(height),
    )

    title_effect_id = "r_basic_title"
    if include_native_titles and stitched_transcript is not None:
        SubElement(
            resources,
            "effect",
            id=title_effect_id,
            name="Basic Title",
            uid=".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti",
        )

    ref_by_key: dict[tuple[str, bool, bool], str] = {}
    next_r = 2

    def _register_asset(
        path: Path,
        dur_sec: float = 30.0,
        *,
        has_video: bool = True,
        has_audio: bool = True,
    ) -> str:
        nonlocal next_r
        key = (str(path.resolve()), has_video, has_audio)
        if key in ref_by_key:
            return ref_by_key[key]
        rid = f"r{next_r}"
        next_r += 1
        ref_by_key[key] = rid
        real_dur = max(dur_sec, _probe_duration_safe(path, dur_sec))
        attrs: dict[str, str] = {
            "id": rid,
            "name": path.name,
            "start": "0/1s",
            "duration": _rat(max(0.25, real_dur), fps),
            "hasVideo": "1" if has_video else "0",
            "hasAudio": "1" if has_audio else "0",
        }
        if has_video:
            attrs["format"] = "r1"
        if has_audio:
            attrs["audioSources"] = "1"
            attrs["audioChannels"] = "2"
            attrs["audioRate"] = "48000"
        asset_el = SubElement(resources, "asset", **attrs)
        SubElement(asset_el, "media-rep", kind="original-media", src=_file_uri(path))
        return rid

    # Determine accurate total duration across EDL, composition, transcript, or A-roll
    total_dur = float(total_duration_override or 0.0)
    if total_dur <= 0.1 and edl and edl.total_duration_sec:
        total_dur = float(edl.total_duration_sec)
    if total_dur <= 0.1 and composition and composition.events:
        total_dur = max(float(e.end_sec) for e in composition.events)
    if total_dur <= 0.1 and a_roll_path is not None:
        total_dur = _probe_duration_safe(a_roll_path, 30.0)
    if total_dur <= 0.1:
        total_dur = 30.0

    library = SubElement(root, "library")
    event_el = SubElement(library, "event", name=project_name)
    proj_el = SubElement(event_el, "project", name=f"{project_name} - DaVinci Resolve Editable")
    seq_el = SubElement(
        proj_el,
        "sequence",
        format="r1",
        duration=_rat(total_dur, fps),
        tcStart="0/1s",
        tcFormat="NDF",
        audioLayout="stereo",
        audioRate="48k",
    )
    spine = SubElement(seq_el, "spine")

    # 1. Primary Storyline (V1 + A1): original camera cuts OR single stitched A-roll
    # Track exact timeline->local mapping for every spine clip so connected clips align frame-accurately!
    spine_segments: list[tuple[Element, float, float, float, float]] = []  # (el, tl_in, tl_out, src_in, speed)
    timeline_cursor = 0.0

    if edl and edl.clips:
        for cut in sorted(edl.clips, key=lambda c: float(getattr(c, "timeline_in_sec", 0.0))):
            src_p = asset_paths.get(cut.source_asset_id) or a_roll_path
            if not src_p:
                continue
            src_in = max(0.0, float(cut.source_in_sec))
            src_out = max(src_in + 0.1, float(cut.source_out_sec))
            src_span = src_out - src_in
            tl_span_raw = float(getattr(cut, "timeline_out_sec", 0.0)) - float(getattr(cut, "timeline_in_sec", 0.0))
            if tl_span_raw > 0.08:
                speed = max(0.5, min(2.0, src_span / tl_span_raw))
            else:
                speed = max(0.5, min(2.0, float(getattr(cut, "speed_ratio", 1.0) or 1.0)))
            tl_dur = max(0.1, src_span / speed)
            rid = _register_asset(src_p, max(src_out + 1.0, src_span), has_video=True, has_audio=True)
            clip_el = SubElement(
                spine,
                "asset-clip",
                ref=rid,
                name=f"{src_p.stem} ({cut.cut_id})",
                offset=_rat(timeline_cursor, fps),
                start=_rat(src_in, fps),
                duration=_rat(tl_dur, fps),
                format="r1",
            )
            if abs(speed - 1.0) > 0.005:
                tmap = SubElement(clip_el, "timeMap")
                SubElement(tmap, "timept", time="0/1s", value=_rat(src_in, fps), interp="linear")
                SubElement(tmap, "timept", time=_rat(tl_dur, fps), value=_rat(src_out, fps), interp="linear")
            spine_segments.append((clip_el, timeline_cursor, timeline_cursor + tl_dur, src_in, speed))
            timeline_cursor += tl_dur
        if timeline_cursor > 0.1:
            total_dur = max(total_dur, timeline_cursor)
            seq_el.set("duration", _rat(total_dur, fps))
    elif a_roll_path is not None:
        rid = _register_asset(a_roll_path, total_dur, has_video=True, has_audio=True)
        clip_el = SubElement(
            spine,
            "asset-clip",
            ref=rid,
            name=a_roll_path.stem,
            offset="0/1s",
            start="0/1s",
            duration=_rat(total_dur, fps),
            format="r1",
        )
        spine_segments.append((clip_el, 0.0, total_dur, 0.0, 1.0))
        timeline_cursor = total_dur
    else:
        gap_el = SubElement(spine, "gap", name="Base Gap", offset="0/1s", duration=_rat(total_dur, fps))
        spine_segments.append((gap_el, 0.0, total_dur, 0.0, 1.0))
        timeline_cursor = total_dur

    def _anchor_for_time(tl_sec: float) -> tuple[Element, str]:
        """Return `(parent_spine_element, local_offset_rational)` covering timeline timestamp `tl_sec`."""
        t_clamped = max(0.0, min(max(0.0, total_dur - 0.04), float(tl_sec)))
        for el, tl_in, tl_out, src_in, speed in spine_segments:
            if tl_in - 1e-4 <= t_clamped < tl_out - 1e-4:
                local_sec = src_in + (t_clamped - tl_in) * speed
                return el, _rat(local_sec, fps)
        el, tl_in, _tl_out, src_in, speed = spine_segments[-1]
        local_sec = src_in + max(0.0, t_clamped - tl_in) * speed
        return el, _rat(local_sec, fps)

    # Color LUT reference marker at 0s so editor knows the exact .cube file in 05_Color_LUTs/
    if active_lut_name and spine_segments:
        first_el, first_off = _anchor_for_time(0.0)
        SubElement(
            first_el,
            "marker",
            start=first_off,
            duration=_rat(1.0 / fps, fps),
            value=f"[LUT] Apply 05_Color_LUTs/{active_lut_name} on Color Page",
        )

    ov_map = overlay_clips_by_event_id or {}
    br_overrides = broll_path_overrides or {}
    lane2_ends: list[float] = []
    lane3_ends: list[float] = []

    def _pick_overlay_lane(start_s: float, end_s: float) -> str:
        if not any(prev_end > start_s + 0.05 for prev_end in lane2_ends):
            lane2_ends.append(end_s)
            return "2"
        lane3_ends.append(end_s)
        return "3"

    # 2. Connected Video Lanes: B-Roll (V2 / lane 1) + Transparent Motion Graphics / AE Cards (V3-V4 / lanes 2-3)
    if composition:
        for ev in sorted(composition.events, key=lambda e: (e.start_sec, e.event_id)):
            if ev.track == "captions":
                continue
            ev_dur = max(0.15, float(ev.end_sec - ev.start_sec))
            parent_el, local_off = _anchor_for_time(ev.start_sec)

            # A. Standalone rendered alpha ProRes 4444 overlay clip (Motion Graphics, 3D Objects, AE Slates, Hook, CTA)
            if ev.event_id in ov_map and ov_map[ev.event_id].is_file():
                mov_p = ov_map[ev.event_id]
                rid = _register_asset(mov_p, ev_dur, has_video=True, has_audio=False)
                lane_num = _pick_overlay_lane(ev.start_sec, ev.end_sec)
                lbl_txt = (
                    ev.parameters.get("headline")
                    or ev.parameters.get("title")
                    or ev.parameters.get("hero_word")
                    or ev.parameters.get("word")
                    or ev.effect_id
                )
                SubElement(
                    parent_el,
                    "asset-clip",
                    ref=rid,
                    lane=lane_num,
                    name=f"[{ev.effect_id}] {str(lbl_txt)[:36]}",
                    offset=local_off,
                    start="0/1s",
                    duration=_rat(ev_dur, fps),
                    format="r1",
                )
                continue

            # B. B-Roll / AI Moving Video / AI Image / Comedy Meme (Video Lane V2 / lane 1)
            raw_mp = br_overrides.get(ev.event_id) or (
                Path(str(ev.parameters.get("media_path") or ev.parameters.get("resolved_path")))
                if (ev.parameters.get("media_path") or ev.parameters.get("resolved_path"))
                else None
            )
            if ev.track == "b_roll" and raw_mp is not None:
                mp = Path(raw_mp)
                mode = str(ev.parameters.get("insert_mode") or "overlay_muted")
                is_image_file = mp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                rid = _register_asset(
                    mp,
                    max(ev_dur + 1.0, 5.0),
                    has_video=True,
                    has_audio=not is_image_file,
                )
                src_st = 0.0 if is_image_file else float(ev.parameters.get("source_start_sec", 0.0) or 0.0)
                b_el = SubElement(
                    parent_el,
                    "asset-clip",
                    ref=rid,
                    lane="1",
                    name=f"[{mode}] {mp.stem}",
                    offset=local_off,
                    start=_rat(src_st, fps),
                    duration=_rat(ev_dur, fps),
                    format="r1",
                )
                if not is_image_file:
                    if mode == "overlay_muted":
                        SubElement(b_el, "adjust-volume", amount="-96dB")
                    elif mode == "overlay_ducked_sfx":
                        vol = float(ev.parameters.get("broll_volume_db", -16.0) or -16.0)
                        SubElement(b_el, "adjust-volume", amount=f"{vol:.1f}dB")
                continue

            # C. Camera Zoom / Video FX (Editable inspector marker so editor can adjust/remove cleanly)
            if ev.track == "video_fx":
                scale_v = ev.parameters.get("scale_to") or ev.parameters.get("max_scale") or 1.06
                SubElement(
                    parent_el,
                    "marker",
                    start=local_off,
                    duration=_rat(ev_dur, fps),
                    value=f"[FX:{ev.effect_id}] scale={scale_v}",
                )
                continue

            # D. Fallback marker for non-rendered graphic events (lightweight single-file FCPXML mode)
            if ev.track in ("motion_graphics", "3d_objects", "typography", "behind_subject"):
                lbl_txt = ev.parameters.get("headline") or ev.parameters.get("title") or ev.event_id
                SubElement(
                    parent_el,
                    "marker",
                    start=local_off,
                    duration=_rat(ev_dur, fps),
                    value=f"[{ev.effect_id}] {lbl_txt}",
                )

    # 3. Connected Audio Lanes: SFX (lane -1 / -4), Background Music (lane -2), Enhanced Dialogue (lane -3)
    sfx_map = sfx_files_by_id or {}
    if composition and composition.audio_mix:
        sfx_lane1_end = -1.0
        for sfx_ev in sorted(composition.audio_mix.sfx_events, key=lambda s: s.timestamp_sec):
            sfx_p = sfx_map.get(sfx_ev.sfx_id)
            if not sfx_p or not sfx_p.is_file():
                continue
            sfx_dur = _probe_duration_safe(sfx_p, 0.5)
            sfx_rid = _register_asset(sfx_p, sfx_dur, has_video=False, has_audio=True)
            parent_el, local_off = _anchor_for_time(sfx_ev.timestamp_sec)
            lane_a = "-1" if sfx_ev.timestamp_sec >= sfx_lane1_end else "-4"
            if lane_a == "-1":
                sfx_lane1_end = sfx_ev.timestamp_sec + sfx_dur
            a_el = SubElement(
                parent_el,
                "asset-clip",
                ref=sfx_rid,
                lane=lane_a,
                name=f"[SFX] {sfx_ev.sfx_id}",
                offset=local_off,
                start="0/1s",
                duration=_rat(sfx_dur, fps),
            )
            SubElement(a_el, "adjust-volume", amount=f"{float(sfx_ev.gain_db):.1f}dB")

        if music_file_path is not None and music_file_path.is_file():
            m_dur = min(total_dur, _probe_duration_safe(music_file_path, total_dur))
            m_rid = _register_asset(music_file_path, m_dur, has_video=False, has_audio=True)
            parent_el, local_off = _anchor_for_time(0.0)
            m_el = SubElement(
                parent_el,
                "asset-clip",
                ref=m_rid,
                lane="-2",
                name=f"[MUSIC] {composition.audio_mix.music_track_id or music_file_path.stem}",
                offset=local_off,
                start="0/1s",
                duration=_rat(m_dur, fps),
            )
            SubElement(m_el, "adjust-volume", amount=f"{float(composition.audio_mix.music_base_db):.1f}dB")

    if enhanced_dialogue_wav is not None and enhanced_dialogue_wav.is_file():
        d_dur = min(total_dur, _probe_duration_safe(enhanced_dialogue_wav, total_dur))
        d_rid = _register_asset(enhanced_dialogue_wav, d_dur, has_video=False, has_audio=True)
        parent_el, local_off = _anchor_for_time(0.0)
        d_el = SubElement(
            parent_el,
            "asset-clip",
            ref=d_rid,
            lane="-3",
            name="[VOICE] AI Enhanced Dialogue Stem (Enable/Mute to Compare)",
            offset=local_off,
            start="0/1s",
            duration=_rat(d_dur, fps),
            enabled="0",
        )
        SubElement(d_el, "adjust-volume", amount="0.0dB")

    # 4. Native Editable DaVinci Resolve Subtitle Titles (Video Lane V5 / lane 4) + Chapter Markers
    if stitched_transcript is not None:
        pages = (
            build_spoken_phonetic_subtitle_pages(stitched_transcript, min_words=3, max_words=7)
            if subtitle_mode == "spoken_phonetic"
            else build_english_subtitle_pages(stitched_transcript, min_words=3, max_words=7)
        )
        # Extract palette highlight color for editable title styling
        accent_hex = "#F3C623"
        if composition and isinstance(composition.adaptive_style, dict):
            accent_hex = str(composition.adaptive_style.get("highlight_hex") or accent_hex)
        accent_rgba = _hex_to_fcpxml_rgba(accent_hex)
        y_pos_px = -int(height * 0.28) if height > width else -int(height * 0.36)

        for idx_pg, pg in enumerate(pages, start=1):
            words_list = [str(w.get("text", "")).strip() for w in pg.get("words", []) if str(w.get("text", "")).strip()]
            if not words_list:
                continue
            txt = " ".join(words_list)
            st = float(pg.get("start_sec", 0.0))
            en = max(st + 0.25, float(pg.get("end_sec", st + 1.0)))
            parent_el, local_off = _anchor_for_time(st)

            if include_native_titles:
                # Split cleanly into 2 balanced lines matching the rendered video
                mid = max(1, len(words_list) // 2) if len(words_list) >= 4 else len(words_list)
                line1 = " ".join(words_list[:mid])
                line2 = " ".join(words_list[mid:])
                t_el = SubElement(
                    parent_el,
                    "title",
                    ref=title_effect_id,
                    lane="4",
                    name=f"Sub {idx_pg:02d}: {txt[:28]}",
                    offset=local_off,
                    start="3600/1s",
                    duration=_rat(en - st, fps),
                )
                SubElement(
                    t_el, "param", name="Position", key="9999/999166631/999166633/1/100/101", value=f"0 {y_pos_px}"
                )
                text_el = SubElement(t_el, "text")
                ts1_id = f"ts_{idx_pg}_1"
                ts2_id = f"ts_{idx_pg}_2"
                s1 = SubElement(text_el, "text-style", ref=ts1_id)
                s1.text = line1 + ("\n" if line2 else "")
                if line2:
                    s2 = SubElement(text_el, "text-style", ref=ts2_id)
                    s2.text = line2

                def1 = SubElement(t_el, "text-style-def", id=ts1_id)
                SubElement(
                    def1,
                    "text-style",
                    font="Georgia",
                    fontSize=str(54 if height > width else 46),
                    fontFace="Bold",
                    fontColor="1 1 1 1",
                    alignment="center",
                    shadowColor="0 0 0 0.85",
                    shadowOffset="2 3",
                )
                if line2:
                    def2 = SubElement(t_el, "text-style-def", id=ts2_id)
                    SubElement(
                        def2,
                        "text-style",
                        font="Georgia",
                        fontSize=str(60 if height > width else 50),
                        fontFace="Bold Italic",
                        fontColor=accent_rgba,
                        alignment="center",
                        shadowColor="0 0 0 0.85",
                        shadowOffset="2 3",
                    )
            else:
                SubElement(parent_el, "chapter-marker", start=local_off, duration=_rat(en - st, fps), value=txt)

    xml_body = tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body
