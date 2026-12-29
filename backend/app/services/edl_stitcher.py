"""Stage 3 EDL math, pause/filler trimmer, transcript remapping, and freeze-free FFmpeg A-Roll stitcher."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from app.core.ffmpeg_utils import (
    FFmpegError,
    escape_filter_path,
    probe_media,
    run_ffmpeg,
    run_ffmpeg_adaptive_encode,
    run_ffmpeg_hwaccel,
)
from app.schemas.edl import AudioMasteringSettings, EDLClip, MasterCutEDL, Resolution
from app.schemas.script import ApprovedScriptDocument
from app.schemas.transcript import (
    ClipTranscript,
    TranscriptDocument,
    TranslatedSegmentSpan,
    WordTimestamp,
)
from app.services.aroll_crisp_cleaner import (
    STRICT_FILLER_TOKENS,
    _norm_tok,
    compute_visually_safe_crisp_exclusions,
    is_crisp_filler_token,
)
from app.services.ingestion import generate_video_proxy

ProgressFn = Callable[[float, str], None]

FILLER_TOKENS = set(STRICT_FILLER_TOKENS)


def _is_filler_word(text: str, prev_text: str = "", next_text: str = "") -> bool:
    return is_crisp_filler_token(text, prev_text=prev_text, next_text=next_text)


def _subsplit_range_by_words(
    *,
    asset_id: str,
    s_in: float,
    s_out: float,
    pad_sec: float,
    max_dur: float,
    src_clip: ClipTranscript | None,
    remove_pauses_over_sec: float | None,
    remove_filler_words: bool,
    excluded_word_ids: set[str],
    protected_windows: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Split a take into tight sub-cuts removing pauses, fillers, stutters & repeats while protecting visual demos."""
    if not src_clip or not src_clip.words:
        return [(s_in, s_out)]
    if remove_pauses_over_sec is None and not remove_filler_words and not excluded_word_ids:
        return [(s_in, s_out)]

    prot_wins = list(protected_windows or [])

    def _is_protected(t0: float, t1: float) -> bool:
        for pa, pb in prot_wins:
            if t1 >= pa - 0.12 and t0 <= pb + 0.12:
                return True
        return False

    # Gather words inside this take's raw span
    in_take = [
        w
        for w in src_clip.words
        if (0.5 * (w.start_sec + w.end_sec)) >= s_in - 0.02 and (0.5 * (w.start_sec + w.end_sec)) <= s_out + 0.02
    ]
    if not in_take:
        return [(s_in, s_out)]

    # Determine which words inside `in_take` are actually dropped (honoring visual show-and-tell protection!)
    dropped_ids: set[str] = set()
    for idx_w, w in enumerate(in_take):
        prev_t = in_take[idx_w - 1].text if idx_w > 0 else ""
        next_t = in_take[idx_w + 1].text if idx_w + 1 < len(in_take) else ""
        is_drop = w.id in excluded_word_ids or (
            remove_filler_words and _is_filler_word(w.text, prev_text=prev_t, next_text=next_t)
        )
        if is_drop and not _is_protected(w.start_sec, w.end_sec):
            dropped_ids.add(w.id)

    kept = [w for w in in_take if w.id not in dropped_ids]
    if not kept:
        return []

    # Helper: verify a pause gap against ACTUAL FFmpeg audio silence so we NEVER slice through spoken words!
    real_silences = list(src_clip.silences or [])

    def _gap_has_real_silence(g_start: float, g_end: float) -> bool:
        if not real_silences:
            return (g_end - g_start) >= max(0.55, (remove_pauses_over_sec or 0.40))
        for sp in real_silences:
            ov_s = max(g_start - 0.15, sp.start_sec)
            ov_e = min(g_end + 0.15, sp.end_sec)
            if (ov_e - ov_s) >= 0.25:
                return True
        return False

    # Group contiguous kept words; split ONLY on verified real silence or explicit filler/repeat/excluded removal
    sub_spans: list[tuple[float, float]] = []
    pre_breath = min(0.08, max(0.035, pad_sec))
    post_breath = min(0.11, max(0.05, pad_sec * 1.25))
    group_start = kept[0].start_sec
    group_end = kept[0].end_sec

    for prev_w, curr_w in zip(kept, kept[1:], strict=False):
        gap = curr_w.start_sec - prev_w.end_sec
        dropped_between = any(
            (prev_w.end_sec - 0.01) <= (0.5 * (w.start_sec + w.end_sec)) <= (curr_w.start_sec + 0.01)
            and w.id in dropped_ids
            for w in in_take
            if w.id not in (prev_w.id, curr_w.id)
        )
        pause_too_long = (
            remove_pauses_over_sec is not None
            and gap > max(0.30, remove_pauses_over_sec)
            and not _is_protected(prev_w.end_sec, curr_w.start_sec)
            and _gap_has_real_silence(prev_w.end_sec, curr_w.start_sec)
        )

        # Prevent violent micro-cut stutters on short pauses, while ALWAYS cutting dropped fillers/stutters/repeats!
        cur_seg_len = group_end - group_start
        if dropped_between or (pause_too_long and (cur_seg_len >= 0.90 or gap >= 0.75)):
            # Tighter breath cushion when cutting out an internal filler/stutter so adjacent words stay crisp!
            cut_pre = 0.035 if dropped_between else pre_breath
            cut_post = 0.045 if dropped_between else post_breath
            c_in = max(0.0, group_start - cut_pre)
            c_out = min(max_dur, group_end + cut_post)
            # Never bleed into an adjacent dropped filler word!
            if dropped_between:
                c_out = min(c_out, prev_w.end_sec + 0.04)
            if c_out - c_in >= 0.12:
                sub_spans.append((round(c_in, 4), round(c_out, 4)))
            group_start = curr_w.start_sec
            group_end = curr_w.end_sec
        else:
            group_end = max(group_end, curr_w.end_sec)

    c_in = max(0.0, group_start - pre_breath)
    c_out = min(max_dur, group_end + post_breath)
    if c_out - c_in >= 0.12:
        sub_spans.append((round(c_in, 4), round(c_out, 4)))

    # Merge any tiny overlaps or near-adjacent spans ONLY when NO dropped filler/repeat sits between them!
    def _has_dropped_in_gap(g_a: float, g_b: float) -> bool:
        return any(g_a - 0.01 <= 0.5 * (w.start_sec + w.end_sec) <= g_b + 0.01 for w in in_take if w.id in dropped_ids)

    merged: list[tuple[float, float]] = []
    for st, en in sub_spans:
        if merged and st <= merged[-1][1] + 0.14 and not _has_dropped_in_gap(merged[-1][1], st):
            merged[-1] = (merged[-1][0], max(merged[-1][1], en))
        else:
            merged.append((st, en))
    return merged


def _polish_edl_cut_continuity(
    raw_ranges: list[tuple[str, str, float, float]],
    *,
    clips_by_asset: dict[str, ClipTranscript],
    asset_durations: dict[str, float],
    excluded_word_ids: set[str] | None = None,
    remove_filler_words: bool = True,
) -> list[tuple[str, str, float, float]]:
    """Fast Pre-Stitch A-Roll Cut QA: snap mid-word cuts, merge slivers (NEVER re-absorbing removed fillers!)."""
    if not raw_ranges:
        return raw_ranges
    excl = excluded_word_ids or set()

    def _gap_has_deliberate_drop(asset_id: str, g_start: float, g_end: float) -> bool:
        sc = clips_by_asset.get(asset_id)
        if not sc or not sc.words:
            return False
        for i_w, w in enumerate(sc.words):
            mid = 0.5 * (w.start_sec + w.end_sec)
            if g_start - 0.02 <= mid <= g_end + 0.02:
                prev_t = sc.words[i_w - 1].text if i_w > 0 else ""
                next_t = sc.words[i_w + 1].text if i_w + 1 < len(sc.words) else ""
                if w.id in excl or (
                    remove_filler_words and _is_filler_word(w.text, prev_text=prev_t, next_text=next_t)
                ):
                    return True
        return False

    # 1. Word-boundary snap: never slice through the middle of a KEPT spoken word!
    snapped: list[tuple[str, str, float, float]] = []
    for seg_id, asset_id, s_in, s_out in raw_ranges:
        max_dur = float(asset_durations.get(asset_id) or s_out)
        src_clip = clips_by_asset.get(asset_id)
        if src_clip and src_clip.words:
            for w in src_clip.words:
                if w.id in excl:
                    continue
                if w.start_sec < s_in < w.end_sec and (w.end_sec - s_in) > 0.04:
                    s_in = max(0.0, w.start_sec - 0.045)
                if w.start_sec < s_out < w.end_sec and (s_out - w.start_sec) > 0.04:
                    s_out = min(max_dur, w.end_sec + 0.055)
        snapped.append((seg_id, asset_id, round(s_in, 4), round(max(s_in + 0.05, s_out), 4)))

    # 2. Merge choppy same-asset micro-slivers ONLY if NO deliberately dropped filler/stutter sits in the gap!
    merged: list[tuple[str, str, float, float]] = []
    for item in snapped:
        seg_id, asset_id, s_in, s_out = item
        if merged and merged[-1][1] == asset_id:
            prev_seg, prev_asset, prev_in, prev_out = merged[-1]
            gap = s_in - prev_out
            is_tiny = (s_out - s_in) < 0.32 or (prev_out - prev_in) < 0.32
            if -0.20 <= gap <= (0.40 if is_tiny else 0.16) and not _gap_has_deliberate_drop(asset_id, prev_out, s_in):
                merged[-1] = (prev_seg, prev_asset, min(prev_in, s_in), max(prev_out, s_out))
                continue
        merged.append(item)

    # 3. Drop consecutive duplicate false-start takes (>= 75% word overlap, keeping the cleaner 2nd delivery!)
    result_ranges = merged
    if len(merged) > 1 and clips_by_asset:

        def _tokens_for(asset_id: str, s_in: float, s_out: float) -> list[str]:
            sc = clips_by_asset.get(asset_id)
            if not sc or not sc.words:
                return []
            toks = []
            for w in sc.words:
                mid = 0.5 * (w.start_sec + w.end_sec)
                if s_in - 0.02 <= mid <= s_out + 0.02:
                    c = _norm_tok(w.text)
                    if len(c) >= 2:
                        toks.append(c)
            return toks

        deduped: list[tuple[str, str, float, float]] = []
        for idx, cur in enumerate(merged):
            if idx + 1 < len(merged):
                nxt = merged[idx + 1]
                t_cur = _tokens_for(cur[1], cur[2], cur[3])
                t_nxt = _tokens_for(nxt[1], nxt[2], nxt[3])
                if len(t_cur) >= 3 and len(t_nxt) >= 3:
                    overlap = len(set(t_cur) & set(t_nxt)) / float(max(1, min(len(set(t_cur)), len(set(t_nxt)))))
                    if overlap >= 0.78 and (cur[3] - cur[2]) <= (nxt[3] - nxt[2]) * 1.15:
                        continue
            deduped.append(cur)
        result_ranges = deduped or merged

    # 4. Final-Cut Ending Polish:
    #    (a) Trim trailing 1-4 word dangling sentence starts that begin after a >=0.35s pause following
    #        sentence-ending punctuation (. ! ? । ॥) and never finish their thought (e.g. "Taj Mahal only...").
    #    (b) Give the final spoken word a clean +0.20s breath tail so the closing syllable is NEVER chopped off!
    if result_ranges and clips_by_asset:
        f_seg, f_asset, f_in, f_out = result_ranges[-1]
        sc = clips_by_asset.get(f_asset)
        max_dur = float(asset_durations.get(f_asset) or f_out)
        if sc and sc.words:
            kept_in_final = [
                (i_w, w)
                for i_w, w in enumerate(sc.words)
                if w.id not in excl and (f_in - 0.04) <= (0.5 * (w.start_sec + w.end_sec)) <= (f_out + 0.04)
            ]
            if kept_in_final:
                _sent_end = (".", "!", "?", "।", "॥")
                last_kept_idx, last_kept_w = kept_in_final[-1]
                # (a) Check for dangling 1-4 word unfinished clause after a completed sentence + pause
                if not last_kept_w.text.rstrip().endswith(_sent_end) and len(kept_in_final) >= 4:
                    for pos_k in range(len(kept_in_final) - 2, max(-1, len(kept_in_final) - 6), -1):
                        _, cand_w = kept_in_final[pos_k]
                        next_in_final = kept_in_final[pos_k + 1][1]
                        trailing_cnt = len(kept_in_final) - 1 - pos_k
                        pause_after = next_in_final.start_sec - cand_w.end_sec
                        if (
                            1 <= trailing_cnt <= 4
                            and cand_w.text.rstrip().endswith(_sent_end)
                            and pause_after >= 0.35
                            and (cand_w.end_sec - f_in) >= 1.0
                        ):
                            safe_trim = min(max_dur, next_in_final.start_sec - 0.05, cand_w.end_sec + 0.18)
                            f_out = round(max(f_in + 0.25, safe_trim), 4)
                            kept_in_final = kept_in_final[: pos_k + 1]
                            last_kept_idx, last_kept_w = kept_in_final[-1]
                            break

                # (b) Ensure clean +0.20s breath tail after final kept word without bleeding into next spoken word
                tail_cap = max_dur
                if last_kept_idx + 1 < len(sc.words):
                    nxt_src_w = sc.words[last_kept_idx + 1]
                    if nxt_src_w.start_sec > last_kept_w.end_sec:
                        tail_cap = min(tail_cap, max(last_kept_w.end_sec + 0.06, nxt_src_w.start_sec - 0.05))
                desired_out = min(tail_cap, last_kept_w.end_sec + 0.20)
                if desired_out > f_out:
                    f_out = round(desired_out, 4)
                result_ranges[-1] = (f_seg, f_asset, f_in, f_out)

    return result_ranges


def build_master_cut_edl(
    approved_script: ApprovedScriptDocument,
    approved_script_version: int,
    asset_durations: dict[str, float],
    *,
    transcript: TranscriptDocument | None = None,
    asset_paths: dict[str, Path] | None = None,
    cache_dir: Path | None = None,
    fps: int = 30,
    resolution: Resolution | None = None,
) -> MasterCutEDL:
    """Build a deterministic MasterCutEDL with visual-safe filler/stutter/repeat removal and timeline math."""
    included_segments = sorted(
        (seg for seg in approved_script.segments if seg.included),
        key=lambda s: s.order,
    )
    if not included_segments:
        raise ValueError("Cannot build MasterCutEDL: no included segments in approved script.")

    pad_sec = approved_script.cut_padding_ms / 1000.0
    clips_by_asset = {c.asset_id: c for c in transcript.clips} if transcript else {}
    base_excluded_words = set(approved_script.excluded_word_ids or [])
    all_excluded_words = set(base_excluded_words)

    raw_ranges: list[tuple[str, str, float, float]] = []
    for seg in included_segments:
        take = next((t for t in seg.takes if t.take_id == seg.selected_take_id), None)
        if not take:
            raise ValueError(f"Segment '{seg.segment_id}' references missing take '{seg.selected_take_id}'.")
        max_dur = asset_durations.get(take.asset_id)
        if max_dur is None or max_dur <= 0.0:
            raise ValueError(f"Missing source duration for asset '{take.asset_id}'.")

        s_in = max(0.0, take.start_sec - pad_sec)
        s_out = min(max_dur, take.end_sec + pad_sec)
        if s_out - s_in < 0.05:
            s_out = min(max_dur, s_in + 0.05)

        src_clip = clips_by_asset.get(take.asset_id)
        take_excluded = set(base_excluded_words)
        prot_windows: list[tuple[float, float]] = []
        if src_clip is not None and (approved_script.remove_filler_words or approved_script.remove_pauses_over_sec):
            vid_path = (asset_paths or {}).get(take.asset_id)
            auto_excl, prot_windows = compute_visually_safe_crisp_exclusions(
                src_clip,
                s_in=s_in,
                s_out=s_out,
                video_path=vid_path,
                remove_fillers=bool(approved_script.remove_filler_words),
                remove_repeats=bool(approved_script.remove_filler_words),
                remove_pauses_over_sec=approved_script.remove_pauses_over_sec,
                enable_ai_disfluency_pass=bool(approved_script.remove_filler_words),
                project_id=approved_script.project_id,
                cache_dir=cache_dir,
            )
            take_excluded |= auto_excl
            all_excluded_words |= auto_excl

        sub_cuts = _subsplit_range_by_words(
            asset_id=take.asset_id,
            s_in=s_in,
            s_out=s_out,
            pad_sec=pad_sec,
            max_dur=max_dur,
            src_clip=src_clip,
            remove_pauses_over_sec=approved_script.remove_pauses_over_sec,
            remove_filler_words=approved_script.remove_filler_words,
            excluded_word_ids=take_excluded,
            protected_windows=prot_windows,
        )
        for sub_in, sub_out in sub_cuts:
            raw_ranges.append((seg.segment_id, take.asset_id, round(sub_in, 4), round(sub_out, 4)))

    if not raw_ranges:
        raise ValueError("All words were excluded; keep at least one active word/segment to stitch.")

    # Pre-Stitch A-Roll Continuity QA: snap mid-word cuts, preserve deliberate filler/stutter snips & drop dupes!
    raw_ranges = _polish_edl_cut_continuity(
        raw_ranges,
        clips_by_asset=clips_by_asset,
        asset_durations=asset_durations,
        excluded_word_ids=all_excluded_words,
        remove_filler_words=bool(approved_script.remove_filler_words),
    )

    # Clamp audio fade/crossfade ms safely so it never exceeds 1/3 of shortest cut
    min_cut_dur = min(out_s - in_s for _, _, in_s, out_s in raw_ranges)
    requested_cf_sec = approved_script.crossfade_ms / 1000.0
    effective_cf_sec = min(requested_cf_sec, max(0.0, min_cut_dur / 3.0))
    effective_cf_ms = int(round(effective_cf_sec * 1000.0))

    speed = max(0.85, min(1.35, float(getattr(approved_script, "pacing_speed", 1.0) or 1.0)))
    clips: list[EDLClip] = []
    cursor = 0.0
    for idx, (seg_id, asset_id, s_in, s_out) in enumerate(raw_ranges):
        dur = round((s_out - s_in) / speed, 4)
        # Sequential timeline (matches freeze-free CFR concat with pop-free audio micro-ramps)
        t_in = round(cursor, 4)
        t_out = round(t_in + dur, 4)
        clips.append(
            EDLClip(
                cut_id=f"cut_{idx + 1:03d}",
                segment_id=seg_id,
                source_asset_id=asset_id,
                source_in_sec=s_in,
                source_out_sec=s_out,
                timeline_in_sec=t_in,
                timeline_out_sec=t_out,
            )
        )
        cursor = t_out

    return MasterCutEDL(
        project_id=approved_script.project_id,
        approved_script_version=approved_script_version,
        fps=fps,
        resolution=resolution or Resolution(),
        audio_settings=AudioMasteringSettings(
            crossfade_ms=effective_cf_ms,
            target_lufs=approved_script.target_lufs,
            true_peak_db=-1.5,
            denoise_enabled=approved_script.denoise_enabled,
        ),
        pacing_speed=speed,
        clips=clips,
        total_duration_sec=clips[-1].timeline_out_sec,
    )


def remap_transcript_to_edl(transcript: TranscriptDocument, edl: MasterCutEDL) -> TranscriptDocument:
    """Deterministically remap word-level timestamps AND bilingual translated spans onto the stitched A-roll."""
    by_asset = {clip.asset_id: clip for clip in transcript.clips}
    speed = max(0.85, min(1.35, float(getattr(edl, "pacing_speed", 1.0) or 1.0)))
    remapped_words: list[WordTimestamp] = []
    remapped_trans: list[TranslatedSegmentSpan] = []

    for cut in edl.clips:
        src_clip = by_asset.get(cut.source_asset_id)
        if not src_clip:
            continue
        for w in src_clip.words:
            midpoint = 0.5 * (w.start_sec + w.end_sec)
            if midpoint < cut.source_in_sec - 1e-4 or midpoint > cut.source_out_sec + 1e-4:
                continue
            rel_start = max(0.0, w.start_sec - cut.source_in_sec) / speed
            rel_end = min(cut.source_out_sec - cut.source_in_sec, w.end_sec - cut.source_in_sec) / speed
            new_start = round(cut.timeline_in_sec + rel_start, 4)
            new_end = round(max(new_start + 0.01, min(cut.timeline_out_sec, cut.timeline_in_sec + rel_end)), 4)
            remapped_words.append(
                WordTimestamp(
                    id=w.id,
                    text=w.text,
                    start_sec=new_start,
                    end_sec=new_end,
                    confidence=w.confidence,
                    speaker=w.speaker,
                )
            )

        for sp in src_clip.translated_segments:
            ov_start = max(cut.source_in_sec, sp.start_sec)
            ov_end = min(cut.source_out_sec, sp.end_sec)
            if ov_end - ov_start >= 0.18:
                t_s = round(cut.timeline_in_sec + (ov_start - cut.source_in_sec) / speed, 3)
                t_e = round(min(cut.timeline_out_sec, cut.timeline_in_sec + (ov_end - cut.source_in_sec) / speed), 3)
                if t_e > t_s:
                    sp_dur = max(0.05, sp.end_sec - sp.start_sec)
                    en_words = (sp.english_text or "").split()
                    if en_words and (ov_end - ov_start) < sp_dur * 0.88:
                        f0 = max(0.0, min(1.0, (ov_start - sp.start_sec) / sp_dur))
                        f1 = max(f0, min(1.0, (ov_end - sp.start_sec) / sp_dur))
                        i0 = int(round(f0 * len(en_words)))
                        i1 = max(i0 + 1, int(round(f1 * len(en_words))))
                        sliced_en = " ".join(en_words[i0:i1]).strip()
                    else:
                        sliced_en = sp.english_text
                    if sliced_en:
                        remapped_trans.append(
                            TranslatedSegmentSpan(
                                start_sec=t_s,
                                end_sec=t_e,
                                text=sp.text,
                                english_text=sliced_en,
                            )
                        )

    primary_lang = transcript.clips[0].language if transcript.clips else "en"
    full_en = " ".join(sp.english_text for sp in remapped_trans if sp.english_text).strip()
    stitched_clip = ClipTranscript(
        asset_id="a_roll",
        duration_sec=edl.total_duration_sec,
        language=primary_lang,
        english_translation=full_en,
        translated_segments=remapped_trans,
        words=remapped_words,
        silences=[],
    )
    return TranscriptDocument(project_id=edl.project_id, clips=[stitched_clip])


def measure_loudness_lufs(
    media_path: Path,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.5,
) -> dict[str, float | None]:
    """Run FFmpeg loudnorm analysis pass and parse integrated LUFS & true peak JSON stats."""
    import subprocess

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-i",
        str(media_path),
        "-af",
        f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180, check=False)
    stderr = proc.stderr or ""
    match = re.search(r"\{[\s\S]*?\"input_i\"[\s\S]*?\}", stderr)
    if not match:
        return {"input_i": None, "input_tp": None, "input_lra": None, "input_thresh": None, "target_offset": None}

    raw = json.loads(match.group(0))

    def _to_float(val: str | float | None) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
            return None if (f != f or abs(f) == float("inf")) else f
        except (TypeError, ValueError):
            return None

    return {
        "input_i": _to_float(raw.get("input_i")),
        "input_tp": _to_float(raw.get("input_tp")),
        "input_lra": _to_float(raw.get("input_lra")),
        "input_thresh": _to_float(raw.get("input_thresh")),
        "target_offset": _to_float(raw.get("target_offset")),
    }


def assess_handheld_camera_shake(video_path: Path, sample_triplets: int = 12) -> float:
    """Estimate handheld camera jitter in 720p-normalized pixels/frame using fast OpenCV phase correlation.

    Distinguishes erratic handheld shake (high frame-to-frame velocity reversal `|v2 - v1|`) from
    steady tripod talking-head shots (~0.0-0.4 px) and intentional smooth camera pans (~0.5-0.9 px).
    Runs in ~0.12s on 720p/1080p clips so steady studio videos skip stabilization at near-zero cost.
    """
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return 0.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames < 8:
            return 0.0

        n_samples = max(4, min(sample_triplets, max(4, (total_frames - 4) // 4)))
        start_f = max(1, int(total_frames * 0.05))
        end_f = max(start_f + 3, int(total_frames * 0.95) - 3)
        indices = np.linspace(start_f, end_f, n_samples, dtype=int)

        accel_vals: list[float] = []
        vel_vals: list[float] = []
        hann: np.ndarray | None = None
        scale_to_720: float = 1.0

        def _prep_gray(bgr: np.ndarray) -> np.ndarray:
            h, w = bgr.shape[:2]
            tw = 240
            th = max(64, int(round(h * (tw / float(max(1, w))))))
            small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok0, f0 = cap.read()
            ok1, f1 = cap.read()
            ok2, f2 = cap.read()
            if not (ok0 and ok1 and ok2):
                continue
            g0 = _prep_gray(f0)
            g1 = _prep_gray(f1)
            g2 = _prep_gray(f2)
            if hann is None or hann.shape != g0.shape:
                hann = cv2.createHanningWindow((g0.shape[1], g0.shape[0]), cv2.CV_32F)
                scale_to_720 = 720.0 / float(max(1, min(g0.shape[0], g0.shape[1])))

            (dx1, dy1), resp1 = cv2.phaseCorrelate(g0, g1, hann)
            (dx2, dy2), resp2 = cv2.phaseCorrelate(g1, g2, hann)
            # Ignore cut boundaries or blank solid frames (low correlation confidence or giant jump)
            if resp1 < 0.22 or resp2 < 0.22:
                continue
            v1 = math.hypot(dx1, dy1) * scale_to_720
            v2 = math.hypot(dx2, dy2) * scale_to_720
            if v1 > 45.0 or v2 > 45.0:
                continue
            acc = math.hypot(dx2 - dx1, dy2 - dy1) * scale_to_720
            vel_vals.append(0.5 * (v1 + v2))
            accel_vals.append(acc)

        if len(accel_vals) < 3:
            return 0.0
        # Combine 75th-percentile erratic jitter acceleration + median velocity so bursts of handheld shake register
        acc_p75 = float(np.percentile(accel_vals, 75))
        vel_med = float(np.median(vel_vals))
        return round(0.68 * acc_p75 + 0.32 * vel_med, 3)
    finally:
        cap.release()


def stabilize_handheld_video_ffmpeg(
    in_path: Path,
    out_path: Path,
    tmp_dir: Path,
    *,
    smoothing: int = 8,
    maxshift_px: int = 28,
    fixed_zoom_pct: float = 4.0,
    on_progress: ProgressFn | None = None,
) -> bool:
    """Two-pass FFmpeg vidstab handheld video stabilization (fixed zoom -> zero breathing, preserves audio)."""
    trf_path = tmp_dir / f"vidstab_{in_path.stem}.trf"
    trf_esc = escape_filter_path(trf_path)
    try:
        probe = probe_media(in_path)
        dur = max(1.0, float(probe.duration_sec or 10.0))
        if on_progress:
            on_progress(0.0, "Analyzing handheld camera shake (vidstab pass 1/2)...")
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(in_path),
                "-vf",
                f"vidstabdetect=shakiness=5:accuracy=9:stepsize=6:mincontrast=0.25:result='{trf_esc}'",
                "-f",
                "null",
                "-",
            ],
            timeout=max(300, int(dur * 15)),
            expected_duration_sec=dur,
            on_time_progress=(lambda f, _s: on_progress(round(0.45 * f, 3), "Analyzing handheld camera shake (1/2)..."))
            if on_progress
            else None,
        )
        if not trf_path.is_file() or trf_path.stat().st_size < 32:
            return False

        if on_progress:
            on_progress(0.50, "Stabilizing handheld footage smoothly (vidstab pass 2/2)...")
        # Fixed gentle zoom (`optzoom=0:zoom=4`) prevents dynamic zoom-breathing wobble!
        vf_stab = (
            f"vidstabtransform=input='{trf_esc}':smoothing={int(smoothing)}:"
            f"optzoom=0:zoom={float(fixed_zoom_pct):.1f}:interpol=bicubic:"
            f"crop=black:maxshift={int(maxshift_px)}:maxangle=0.06,"
            f"unsharp=5:5:0.45:3:3:0.0"
        )
        run_ffmpeg_adaptive_encode(
            ["-y", "-i", str(in_path), "-vf", vf_stab],
            ["-c:a", "copy", str(out_path)],
            quality="veryfast",
            crf=19,
            timeout=max(360, int(dur * 20)),
            expected_duration_sec=dur,
            on_time_progress=(
                lambda f, _s: on_progress(round(0.50 + 0.50 * f, 3), "Stabilizing handheld footage smoothly (2/2)...")
            )
            if on_progress
            else None,
        )
        return out_path.is_file() and out_path.stat().st_size > 1024
    except Exception:  # noqa: BLE001
        return False
    finally:
        trf_path.unlink(missing_ok=True)


def render_a_roll(
    edl: MasterCutEDL,
    asset_paths: dict[str, Path],
    output_path: Path,
    proxy_path: Path | None = None,
    on_progress: ProgressFn | None = None,
    audio_enhance_preset: str = "stage_mic_hall",
    auto_stabilize_handheld: bool = True,
) -> dict:
    """Freeze-free CFR multi-clip A-roll stitcher with pop-free audio micro-ramps, denoise, and -14 LUFS.

    Normalizes every cut independently to identical resolution, SAR=1, yuv420p, constant frame rate,
    and 48kHz stereo AAC/PCM before concat—completely eliminating VFR iPhone `.MOV` frame freezes at cut seams!
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = output_path.parent.parent / "_temp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    from app.core.storage import ensure_sufficient_disk_space

    ensure_sufficient_disk_space(
        scratch_root,
        min_free_mb=max(12, int(edl.total_duration_sec * 4.5)),
        context_label="A-roll stitching",
    )
    w = edl.resolution.width
    h = edl.resolution.height
    fps = edl.fps
    speed = max(0.85, min(1.35, float(getattr(edl, "pacing_speed", 1.0) or 1.0)))
    fade_sec = min(0.045, max(0.015, edl.audio_settings.crossfade_ms / 1000.0))

    with tempfile.TemporaryDirectory(
        prefix="aroll_stitch_",
        dir=str(scratch_root),
        ignore_cleanup_errors=True,
    ) as tmp_str:
        tmp_dir = Path(tmp_str)
        cut_cache_dir = scratch_root / "cut_cache"
        cut_cache_dir.mkdir(parents=True, exist_ok=True)
        cut_files: list[Path] = []
        total_cuts = len(edl.clips)
        # Cache source dimensions + horizontal->vertical face center ONCE per source asset
        src_probe_cache: dict[str, tuple[int, int, float]] = {}

        for idx, cut in enumerate(edl.clips):
            src_path = asset_paths.get(cut.source_asset_id)
            if not src_path or not src_path.is_file():
                raise FileNotFoundError(f"Source media missing for asset '{cut.source_asset_id}': {src_path}")

            dur = max(0.05, round(cut.source_out_sec - cut.source_in_sec, 4))
            eff_dur = round(dur / speed, 4)
            seg_fade = min(fade_sec, eff_dur / 4.0)
            fade_out_start = max(0.0, eff_dur - seg_fade)

            cut_base_pct = 0.08 + 0.50 * (idx / float(max(total_cuts, 1)))
            cut_span_pct = 0.50 / float(max(total_cuts, 1))

            # Per-project normalized cut cache (auto-deleted with `_temp/` on completion/stop):
            # When 1m/2m/3m shorts remix identical hooks or segments from 8K/4K files, reuse in 0.05s!
            try:
                st_src = src_path.stat()
                cache_sig = (
                    f"{src_path.resolve()}|{st_src.st_size}|{st_src.st_mtime_ns}|"
                    f"{cut.source_in_sec:.4f}|{dur:.4f}|{w}x{h}@{fps}|{speed:.4f}|{seg_fade:.4f}|v3_aa_smooth"
                )
            except OSError:
                cache_sig = (
                    f"{src_path}|{cut.source_in_sec:.4f}|{dur:.4f}|{w}x{h}@{fps}|{speed:.4f}|{seg_fade:.4f}|v3_aa_smooth"
                )
            cache_key = hashlib.sha1(cache_sig.encode("utf-8")).hexdigest()[:20]
            cached_seg = cut_cache_dir / f"cut_{cache_key}.mkv"
            seg_file = tmp_dir / f"seg_{idx:04d}.mkv"

            if cached_seg.is_file() and cached_seg.stat().st_size > 1024:
                if on_progress:
                    on_progress(
                        cut_base_pct + cut_span_pct,
                        f"Reused cached cut {idx + 1}/{total_cuts} ({eff_dur:.2f}s) from {src_path.name}",
                    )
                shutil.copy2(cached_seg, seg_file)
                cut_files.append(seg_file)
                continue

            if on_progress:
                on_progress(
                    cut_base_pct,
                    f"Normalizing cut {idx + 1}/{total_cuts} ({eff_dur:.2f}s) "
                    f"from {src_path.name} to {w}x{h}@{fps}fps...",
                )

            # Probe source dimensions once per file so 8K/4K -> 720p/1080p uses anti-aliased `flags=area`
            # (eliminating high-frequency shimmering crawl!) and horizontal -> vertical centers the face.
            src_key = str(src_path.resolve())
            if src_key not in src_probe_cache:
                try:
                    sp_info = probe_media(src_path)
                    s_w = int(sp_info.width or w)
                    s_h = int(sp_info.height or h)
                    cx_f = 0.5
                    if h > w and s_w > s_h * 1.05:
                        from app.services.visual_analysis import detect_speaker_face_center_norm

                        cx_f, _, _ = detect_speaker_face_center_norm(src_path)
                    src_probe_cache[src_key] = (s_w, s_h, cx_f)
                except Exception:  # noqa: BLE001
                    src_probe_cache[src_key] = (w, h, 0.5)
            s_w, s_h, cx_f = src_probe_cache[src_key]
            downscale_ratio = max(s_w / float(max(1, w)), s_h / float(max(1, h)))
            # `area` box-filter integrates every 8K/4K pixel when shrinking >= 1.8x (zero aliasing shimmer!)
            scale_flags = "area" if downscale_ratio >= 1.8 else "lanczos"

            # Face-centered 9:16 vertical crop for horizontal 16:9 footage -> vertical 9:16 (zero black bars!)
            scale_pad = (
                f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags={scale_flags},"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,"
                f"setsar=1,format=yuv420p"
            )
            if h > w and s_w > s_h * 1.05:
                crop_h = s_h - (s_h % 2)
                crop_w = min(s_w, max(2, int(round(crop_h * (w / float(max(1, h)))))))
                crop_w -= crop_w % 2
                x0 = max(0, min(s_w - crop_w, int(round(cx_f * s_w - crop_w / 2.0))))
                crop_ratio = crop_w / float(max(1, w))
                fl = "area" if crop_ratio >= 1.8 else "lanczos"
                scale_pad = f"crop={crop_w}:{crop_h}:{x0}:0,scale={w}:{h}:flags={fl},setsar=1,format=yuv420p"
            if abs(speed - 1.0) > 1e-3:
                vf = f"{scale_pad},setpts=(PTS-STARTPTS)/{speed:.4f},fps={fps}"
            else:
                vf = f"{scale_pad},setpts=PTS-STARTPTS,fps={fps}"

            af_parts = [
                "asetpts=PTS-STARTPTS",
                "aresample=48000",
                "aformat=sample_fmts=fltp:channel_layouts=stereo",
            ]
            if abs(speed - 1.0) > 1e-3:
                af_parts.append(f"atempo={speed:.4f}")
            if seg_fade >= 0.004:
                af_parts.append(f"afade=t=in:st=0:d={seg_fade:.4f}:curve=qsin")
                af_parts.append(f"afade=t=out:st={fade_out_start:.4f}:d={seg_fade:.4f}:curve=qsin")

            def _on_cut_ff_progress(
                frac: float,
                speed_s: str,
                c_idx: int = idx,
                c_base: float = cut_base_pct,
                c_span: float = cut_span_pct,
                c_dur: float = eff_dur,
                c_name: str = src_path.name,
            ) -> None:
                if on_progress:
                    done_s = min(c_dur, frac * c_dur)
                    sp_txt = f" · {speed_s}" if speed_s else ""
                    on_progress(
                        round(c_base + c_span * frac, 4),
                        f"Normalizing cut {c_idx + 1}/{total_cuts} "
                        f"({done_s:.1f}s/{c_dur:.1f}s{sp_txt}) from {c_name}...",
                    )

            # Use `.mkv` with uncompressed `pcm_s16le` audio to eliminate per-cut AAC priming delay drift!
            run_ffmpeg_adaptive_encode(
                [
                    "-y",
                    "-fflags",
                    "+genpts",
                    "-avoid_negative_ts",
                    "make_zero",
                    "-ss",
                    f"{cut.source_in_sec:.4f}",
                    "-t",
                    f"{dur + 0.10:.4f}",
                    "-i",
                    str(src_path),
                    "-t",
                    f"{eff_dur:.4f}",
                    "-vf",
                    vf,
                    "-af",
                    ",".join(af_parts),
                ],
                [
                    "-max_muxing_queue_size",
                    "4096",
                    "-fps_mode",
                    "cfr",
                    "-r",
                    str(fps),
                    "-g",
                    str(fps),
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(seg_file),
                ],
                quality="ultrafast",
                crf=19,
                long_edge=max(w, h),
                hwaccel_decode=True,
                timeout=max(600, int(dur * 20)),
                expected_duration_sec=eff_dur,
                on_time_progress=_on_cut_ff_progress if on_progress else None,
                stall_timeout=240,
            )
            # Per-cut handheld stabilization BEFORE concat (never stabilizes across hard cuts, and gets cut-cached!)
            if auto_stabilize_handheld and eff_dur >= 1.2 and seg_file.is_file():
                cut_shake = assess_handheld_camera_shake(seg_file, sample_triplets=8)
                if cut_shake >= 1.25:
                    stab_seg = tmp_dir / f"seg_{idx:04d}_stab.mkv"
                    if on_progress:
                        on_progress(
                            round(cut_base_pct + cut_span_pct * 0.85, 4),
                            f"Stabilizing shaky handheld cut {idx + 1}/{total_cuts} ({cut_shake:.1f}px/f)...",
                        )
                    if stabilize_handheld_video_ffmpeg(seg_file, stab_seg, tmp_dir, smoothing=8):
                        post_shake = assess_handheld_camera_shake(stab_seg, sample_triplets=8)
                        if post_shake < cut_shake * 0.90:
                            seg_file.unlink(missing_ok=True)
                            stab_seg.rename(seg_file)
                        else:
                            stab_seg.unlink(missing_ok=True)
            try:
                if seg_file.is_file() and seg_file.stat().st_size > 1024:
                    shutil.copy2(seg_file, cached_seg)
            except OSError:
                pass
            cut_files.append(seg_file)

        if on_progress:
            on_progress(0.64, f"Concatenating {total_cuts} normalized cut(s) seamlessly...")

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in cut_files),
            encoding="utf-8",
        )
        temp_stitched = tmp_dir / "stitched_pre_norm.mp4"
        preset_key = (audio_enhance_preset or "stage_mic_hall").strip().lower()
        use_expo_isolate = bool(edl.audio_settings.denoise_enabled and preset_key == "expo_crowd_isolate")

        if use_expo_isolate:
            # First concat cleanly with raw audio, then run local Silero VAD + proximity spectral voice isolator!
            temp_raw_concat = tmp_dir / "stitched_raw_concat.mkv"
            run_ffmpeg(
                [
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    str(temp_raw_concat),
                ]
            )
            for seg_p in cut_files:
                seg_p.unlink(missing_ok=True)

            if on_progress:
                on_progress(
                    0.66,
                    "Isolating foreground voice from expo PA & crowd noise (preserving light ambience)...",
                )
            from app.services.audio_enhancer import build_dialogue_enhance_filter, isolate_foreground_voice_expo

            iso_wav = tmp_dir / "isolated_voice.wav"
            isolate_foreground_voice_expo(temp_raw_concat, iso_wav)
            post_eq = build_dialogue_enhance_filter("expo_crowd_isolate")
            mux_cmd = [
                "-y",
                "-i",
                str(temp_raw_concat),
                "-i",
                str(iso_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
            ]
            if post_eq:
                mux_cmd.extend(["-af", post_eq])
            mux_cmd.extend(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-shortest", str(temp_stitched)])
            run_ffmpeg(mux_cmd)
            temp_raw_concat.unlink(missing_ok=True)
            iso_wav.unlink(missing_ok=True)
        else:
            af_post = []
            if edl.audio_settings.denoise_enabled and preset_key != "off":
                from app.services.audio_enhancer import build_dialogue_enhance_filter

                enh = build_dialogue_enhance_filter(preset_key)
                if enh:
                    af_post.append(enh)
            # Gentle multi-cut level smoothing capped at max 1.8x (+5.1 dB) so pauses/PA chatter NEVER pump!
            if total_cuts > 1:
                af_post.append("dynaudnorm=f=350:g=19:p=0.90:m=1.8:r=0.45")

            concat_cmd = [
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c:v",
                "copy",
            ]
            if af_post:
                concat_cmd.extend(["-af", ",".join(af_post)])
            concat_cmd.extend(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", str(temp_stitched)])
            run_ffmpeg(concat_cmd)
            # Immediately delete normalized segment intermediates to halve peak scratch disk usage
            for seg_p in cut_files:
                seg_p.unlink(missing_ok=True)

        # Two-pass loudness normalization (-14 LUFS) copying the clean video stream untouched
        if on_progress:
            on_progress(0.74, f"Measuring loudness for {edl.audio_settings.target_lufs} LUFS mastering...")

        target_i = edl.audio_settings.target_lufs
        target_tp = edl.audio_settings.true_peak_db
        stats = measure_loudness_lufs(temp_stitched, target_lufs=target_i, true_peak_db=target_tp)

        if stats["input_i"] is not None and stats["input_tp"] is not None:
            loudnorm_filter = (
                f"loudnorm=I={target_i}:TP={target_tp}:LRA=11:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra'] or 7.0}:"
                f"measured_thresh={stats['input_thresh'] or -24.0}:"
                f"offset={stats['target_offset'] or 0.0}:linear=true"
            )
        else:
            loudnorm_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA=11"

        if on_progress:
            on_progress(0.84, "Mastering final A-roll audio (-14 LUFS)...")

        try:
            run_ffmpeg(
                [
                    "-y",
                    "-i",
                    str(temp_stitched),
                    "-c:v",
                    "copy",
                    "-af",
                    loudnorm_filter,
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )
        except FFmpegError:
            run_ffmpeg(
                [
                    "-y",
                    "-i",
                    str(temp_stitched),
                    "-c:v",
                    "copy",
                    "-af",
                    f"loudnorm=I={target_i}:TP={target_tp}:LRA=11",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )

    final_proxy: str | None = None
    if proxy_path is not None:
        if on_progress:
            on_progress(0.93, "Building 720p preview proxy...")
        generate_video_proxy(output_path, proxy_path, max_height=720)
        final_proxy = str(proxy_path)

    final_probe = probe_media(output_path)
    final_loudness = measure_loudness_lufs(output_path, target_lufs=target_i, true_peak_db=target_tp)

    return {
        "a_roll_path": str(output_path),
        "a_roll_proxy_path": final_proxy,
        "duration_sec": final_probe.duration_sec,
        "measured_lufs": final_loudness["input_i"],
        "measured_tp": final_loudness["input_tp"],
    }


def polish_single_aroll_media(
    in_path: Path,
    out_path: Path,
    *,
    audio_enhance_preset: str = "stage_mic_hall",
    auto_stabilize_handheld: bool = True,
    on_progress: ProgressFn | None = None,
) -> Path:
    """Apply voice enhancement (including Expo Voice Isolate) + auto handheld stabilization to a single A-roll."""
    preset_key = (audio_enhance_preset or "stage_mic_hall").strip().lower()
    probe = probe_media(in_path)
    needs_audio = bool(probe.has_audio and preset_key != "off")
    shake_score = assess_handheld_camera_shake(in_path) if auto_stabilize_handheld else 0.0
    needs_stab = shake_score >= 1.20

    if not needs_audio and not needs_stab:
        return in_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = out_path.parent
    with tempfile.TemporaryDirectory(
        prefix="single_polish_",
        dir=str(scratch_root),
        ignore_cleanup_errors=True,
    ) as tmp_s:
        tmp_dir = Path(tmp_s)
        cur_video = in_path

        if needs_stab:
            stab_mp4 = tmp_dir / "stabilized.mp4"
            if on_progress:
                on_progress(0.10, f"Detected handheld shake ({shake_score:.1f}px/f) — stabilizing smoothly...")
            if stabilize_handheld_video_ffmpeg(
                cur_video,
                stab_mp4,
                tmp_dir,
                smoothing=8,
                on_progress=(lambda p, m: on_progress(round(0.10 + 0.45 * p, 3), m)) if on_progress else None,
            ):
                post_shake = assess_handheld_camera_shake(stab_mp4)
                if post_shake < shake_score * 0.90:
                    cur_video = stab_mp4

        if needs_audio:
            from app.services.audio_enhancer import build_dialogue_enhance_filter, isolate_foreground_voice_expo

            if preset_key == "expo_crowd_isolate":
                if on_progress:
                    on_progress(0.60, "Isolating foreground voice from expo PA & crowd noise...")
                iso_wav = tmp_dir / "isolated_voice.wav"
                isolate_foreground_voice_expo(cur_video, iso_wav)
                post_eq = build_dialogue_enhance_filter("expo_crowd_isolate")
                af_full = f"{post_eq},loudnorm=I=-14:TP=-1.5:LRA=11" if post_eq else "loudnorm=I=-14:TP=-1.5:LRA=11"
                run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(cur_video),
                        "-i",
                        str(iso_wav),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-af",
                        af_full,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(out_path),
                    ]
                )
            else:
                if on_progress:
                    on_progress(0.65, f"Enhancing voice clarity ({preset_key})...")
                enh = build_dialogue_enhance_filter(preset_key)
                af_full = f"{enh},loudnorm=I=-14:TP=-1.5:LRA=11" if enh else "loudnorm=I=-14:TP=-1.5:LRA=11"
                run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(cur_video),
                        "-c:v",
                        "copy",
                        "-af",
                        af_full,
                        "-c:a",
                        "aac",
                        "-b:a",
                        "256k",
                        "-ar",
                        "48000",
                        "-ac",
                        "2",
                        "-movflags",
                        "+faststart",
                        str(out_path),
                    ]
                )
            return out_path if (out_path.is_file() and out_path.stat().st_size > 1024) else cur_video

        if cur_video != in_path:
            shutil.copy2(cur_video, out_path)
            return out_path
    return in_path
