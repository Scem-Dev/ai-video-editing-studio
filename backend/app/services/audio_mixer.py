"""Engine D (audio_fx): Warm studio-grade acoustic Foley cues, subtle ambient bed, and speech-priority ducking."""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.core.ffmpeg_utils import probe_media, run_ffmpeg
from app.schemas.composition import AudioMixConfig


def _write_stereo_wav(path: Path, mono_or_stereo: np.ndarray, sr: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(mono_or_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _lowpass_smooth(sig: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return sig
    kernel = np.hanning(window * 2 + 1).astype(np.float32)
    kernel /= max(1e-6, float(kernel.sum()))
    return np.convolve(sig, kernel, mode="same")


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate warm 1/f pink noise via spectral shaping (zero harsh high-frequency hiss or laser tones)."""
    white = rng.normal(0.0, 1.0, size=n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / 48000.0)
    # Roll off gently above 180Hz and steeply above 2600Hz for cinematic air texture
    weight = 1.0 / np.sqrt(np.maximum(freqs, 60.0))
    weight *= np.exp(-freqs / 2400.0)
    shaped = np.fft.irfft(spec * weight, n=n).astype(np.float32)
    peak = float(np.max(np.abs(shaped)) or 1.0)
    return shaped / peak


def ensure_starter_sfx_library(sfx_root: Path | None = None) -> dict[str, Path]:
    """Generate commercial-grade, peak-normalized Foley SFX cues & upbeat stereo groove beds (`sfx_v3/`)."""
    root = sfx_root or (get_settings().storage_path / "sfx_music")
    sfx_dir = root / "sfx_v3"
    music_dir = root / "music_v3"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    music_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    rng = np.random.default_rng(2026)

    def _make_if_missing(target: Path, builder, *, target_peak: float = 0.84) -> Path:
        if not target.is_file():
            sig = np.asarray(builder(), dtype=np.float32)
            pk = float(np.max(np.abs(sig)) or 0.0)
            if pk > 1e-5 and target_peak > 0.0:
                sig = sig * (target_peak / pk)
            _write_stereo_wav(target, sig, sr=sr)
        return target

    def _air_whoosh(dur: float = 0.24, bright: float = 1.0) -> np.ndarray:
        """Pure filtered-air cloth/camera swish — NO sine-wave laser sweeps!"""
        n = int(sr * dur)
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        env = (np.sin(np.pi * t) ** 2.4).astype(np.float32)
        air_l = _pink_noise(n, rng)
        air_r = _pink_noise(n, rng)
        if bright < 1.0:
            air_l = _lowpass_smooth(air_l, 8)
            air_r = _lowpass_smooth(air_r, 8)
        # Gentle stereo pan from left to right for natural spatial motion
        pan_l = np.sqrt(1.0 - 0.55 * t)
        pan_r = np.sqrt(0.45 + 0.55 * t)
        return np.stack([air_l * env * pan_l * 0.42, air_r * env * pan_r * 0.42], axis=-1)

    def _soft_ui_tap() -> np.ndarray:
        """Subtle 55ms warm low-mid wooden/iOS UI micro-tap."""
        dur = 0.055
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        body = np.sin(2.0 * np.pi * (290.0 * np.exp(-t * 28.0) + 115.0) * t) * np.exp(-t * 62.0)
        transient = _lowpass_smooth(rng.normal(0.0, 0.25, size=n).astype(np.float32), 6) * np.exp(-t * 180.0)
        return (body * 0.42 + transient * 0.25).astype(np.float32)

    def _soft_thump() -> np.ndarray:
        """Clean cinematic sub-bass impact thump for stamps/reveals (no harsh white-noise crackle)."""
        dur = 0.22
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        sub = np.sin(2.0 * np.pi * (95.0 * np.exp(-t * 16.0) + 42.0) * t) * np.exp(-t * 16.0)
        air = _pink_noise(n, rng) * np.exp(-t * 42.0) * 0.18
        return np.clip((sub * 0.52 + air), -0.7, 0.7).astype(np.float32)

    def _warm_swell() -> np.ndarray:
        """Gentle 0.45s filtered-air swell (replaces old cartoon sine slide-whistle riser)."""
        dur = 0.45
        n = int(sr * dur)
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        env = (t**2.2) * np.exp(-np.maximum(0.0, t - 0.82) * 18.0)
        air = _lowpass_smooth(_pink_noise(n, rng), 5)
        return (air * env * 0.36).astype(np.float32)

    def _micro_click() -> np.ndarray:
        dur = 0.028
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        tap = np.sin(2.0 * np.pi * 1100.0 * t) * np.exp(-t * 220.0)
        return (tap * 0.32).astype(np.float32)

    def _warm_chime() -> np.ndarray:
        """Soft acoustic marimba fifth (F4 + C5) with fast warm decay."""
        dur = 0.36
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        f1 = np.sin(2.0 * np.pi * 349.23 * t) * np.exp(-t * 11.0)
        f2 = np.sin(2.0 * np.pi * 523.25 * t) * np.exp(-t * 14.0)
        env_in = np.minimum(1.0, t / 0.008)
        return ((0.28 * f1 + 0.18 * f2) * env_in).astype(np.float32)

    def _music_bed() -> np.ndarray:
        """Warm, ultra-subtle low-frequency felt-piano/pad texture that sits invisibly beneath speech."""
        dur = 12.0
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Warm low octave fifths (D2, A2, E3, F#3) with gentle breathing envelope
        freqs = [73.42, 110.0, 164.81, 185.0]
        pad = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) / len(freqs)
        breath = 0.75 + 0.25 * np.sin(2.0 * np.pi * (t / 6.0))
        fade_edges = np.minimum(1.0, np.minimum(t / 0.4, (dur - t) / 0.4))
        return (0.14 * pad * breath * fade_edges).astype(np.float32)

    def _eclipse_whoosh() -> np.ndarray:
        """Eclipse stereo-panned directional poster throw whoosh (ported from Eclipse mix.py)."""
        dur = 0.42
        n = int(sr * dur)
        k = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        peak = 0.45
        env = np.where(k < peak, (k / peak) ** 2.6, ((1.0 - k) / (1.0 - peak)) ** 1.7).astype(np.float32)
        nz = _pink_noise(n, rng)
        lo = _lowpass_smooth(nz, 14)
        hi = nz - lo
        sig = (lo * 1.1 + hi * (0.25 + 0.75 * env)) * env
        sig /= float(np.max(np.abs(sig)) or 1.0)
        pan_p = np.linspace(-0.75, 0.75, n, dtype=np.float32)
        th = (pan_p + 1.0) * (np.pi / 4.0)
        return np.stack([sig * np.cos(th) * 0.45, sig * np.sin(th) * 0.45], axis=-1)

    def _eclipse_bulb() -> np.ndarray:
        """Eclipse tungsten light-bulb flicker + soft glass filament ring."""
        dur = 0.50
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        x = np.zeros(n, dtype=np.float32)
        for a0, a1 in ((0.0, 0.05), (0.10, 0.15), (0.20, 0.50)):
            i0, i1 = int(a0 * sr), min(n, int(a1 * sr))
            seg_t = np.arange(i1 - i0, dtype=np.float32) / sr
            x[i0:i1] = np.sign(np.sin(2.0 * np.pi * 100.0 * seg_t)) * 0.35 + rng.normal(0.0, 0.28, i1 - i0)
        x = _lowpass_smooth(x, 6) * np.exp(-t * 4.5) * 0.24
        ring = np.sin(2.0 * np.pi * 2460.0 * t) * np.exp(-t * 8.0) * 0.04
        return (x + ring).astype(np.float32)

    def _eclipse_ticks() -> np.ndarray:
        """Eclipse accelerating watch-tick burst for draining pie timer."""
        dur = 0.90
        n = int(sr * dur)
        out = np.zeros(n, dtype=np.float32)
        pos, dt, idx = 0.0, 0.22, 0
        while pos < dur - 0.04:
            i0 = int(pos * sr)
            tn = int(0.025 * sr)
            t = np.arange(tn, dtype=np.float32) / sr
            freq = 2800.0 if idx % 2 == 0 else 2200.0
            tick = np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 190.0) * (0.28 if idx % 2 == 0 else 0.20)
            end = min(n, i0 + tn)
            out[i0:end] += tick[: end - i0]
            pos += dt
            dt = max(0.06, dt * 0.86)
            idx += 1
        return out

    def _eclipse_boom() -> np.ndarray:
        """Eclipse deep cinematic finale impact boom (110Hz -> 32Hz sweep + sub air)."""
        dur = 1.25
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        k = (t / dur) ** 0.5
        freqs = 110.0 * ((32.0 / 110.0) ** k)
        sub = np.sin(2.0 * np.pi * np.cumsum(freqs) / sr) * np.exp(-t * 3.0) * 0.65
        air = _lowpass_smooth(_pink_noise(n, rng), 18) * np.exp(-t * 9.0) * 0.25
        return np.clip(sub + air, -0.85, 0.85).astype(np.float32)

    def _agency_ui_pop() -> np.ndarray:
        """Modern After Effects bubbly pitch-up UI pop (for behind-head badges & cards)."""
        dur = 0.085
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freqs = 310.0 + 480.0 * (1.0 - np.exp(-t * 48.0))
        sig = np.sin(2.0 * np.pi * np.cumsum(freqs) / sr) * np.exp(-t * 42.0) * np.minimum(1.0, t / 0.004)
        return (sig * 0.45).astype(np.float32)

    def _agency_keyboard_type() -> np.ndarray:
        """Crisp mechanical keyboard typing burst (for behind-head Google Search bar)."""
        dur = 1.10
        n = int(sr * dur)
        out = np.zeros((n, 2), dtype=np.float32)
        pos = 0.04
        k_idx = 0
        while pos < dur - 0.06:
            i0 = int(pos * sr)
            tn = int(0.030 * sr)
            t = np.arange(tn, dtype=np.float32) / sr
            click_f = 1850.0 + (k_idx % 4) * 260.0
            body = np.sin(2.0 * np.pi * click_f * t) * np.exp(-t * 210.0) * 0.24
            clack = _lowpass_smooth(rng.normal(0.0, 0.35, tn).astype(np.float32), 4) * np.exp(-t * 260.0)
            key_s = body + clack
            pan_v = 0.35 if k_idx % 2 == 0 else -0.35
            end = min(n, i0 + tn)
            seg = key_s[: end - i0]
            out[i0:end, 0] += seg * (0.65 - pan_v * 0.3)
            out[i0:end, 1] += seg * (0.65 + pan_v * 0.3)
            pos += float(rng.uniform(0.065, 0.115))
            k_idx += 1
        return np.clip(out, -0.75, 0.75)

    def _agency_counter_ticks() -> np.ndarray:
        """Rapid ascending digital ticks for rolling ₹ price counter pills."""
        dur = 1.05
        n = int(sr * dur)
        out = np.zeros(n, dtype=np.float32)
        pos, step, idx = 0.02, 0.055, 0
        while pos < dur - 0.05:
            i0 = int(pos * sr)
            tn = int(0.022 * sr)
            t = np.arange(tn, dtype=np.float32) / sr
            freq = 1200.0 + idx * 55.0
            tick = np.sin(2.0 * np.pi * min(3400.0, freq) * t) * np.exp(-t * 220.0) * 0.22
            end = min(n, i0 + tn)
            out[i0:end] += tick[: end - i0]
            pos += step
            step = min(0.11, step * 1.06)
            idx += 1
        return out

    def _agency_cash_snap() -> np.ndarray:
        """Crisp paper/cash bill fan rustle followed by warm metallic confirmation ping."""
        dur = 0.38
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        rustle = (_pink_noise(n, rng) - _lowpass_smooth(_pink_noise(n, rng), 10)) * np.exp(-t * 14.0) * 0.30
        ping_t = np.maximum(0.0, t - 0.10)
        ping = (
            (np.sin(2.0 * np.pi * 1046.5 * ping_t) * 0.18 + np.sin(2.0 * np.pi * 1568.0 * ping_t) * 0.12)
            * np.exp(-ping_t * 14.0)
            * (t >= 0.10)
        )
        return np.clip(rustle + ping, -0.75, 0.75).astype(np.float32)

    def _agency_pencil_write() -> np.ndarray:
        """Organic graphite pencil-on-paper scribble strokes."""
        dur = 0.65
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        strokes = (
            (0.5 + 0.5 * np.sin(2.0 * np.pi * 7.5 * t)) ** 2
            * np.minimum(1.0, t / 0.05)
            * np.minimum(1.0, (dur - t) / 0.08)
        )
        grit = _pink_noise(n, rng) - _lowpass_smooth(_pink_noise(n, rng), 16)
        return (grit * strokes * 0.28).astype(np.float32)

    def _agency_clapper_snap() -> np.ndarray:
        """Crisp wooden production slate clapper pop."""
        dur = 0.14
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        wood = np.sin(2.0 * np.pi * 680.0 * t) * np.exp(-t * 58.0) * 0.38
        snap = _lowpass_smooth(rng.normal(0.0, 0.6, n).astype(np.float32), 3) * np.exp(-t * 110.0) * 0.42
        return np.clip(wood + snap, -0.8, 0.8).astype(np.float32)

    def _agency_groove_bed() -> np.ndarray:
        """Upbeat commercial stereo funk/hip-hop groove bed (104 BPM, deep sub kick + crisp hats, wide vocal pocket)."""
        bpm = 104.0
        beat = 60.0 / bpm
        bars = 4
        dur = beat * 4.0 * bars
        n = int(sr * dur)
        out = np.zeros((n, 2), dtype=np.float32)

        def _mix_in(sig: np.ndarray, start_s: float, gain: float = 1.0, pan: float = 0.0) -> None:
            i0 = int(start_s * sr)
            if i0 >= n:
                return
            end = min(n, i0 + len(sig))
            seg = sig[: end - i0] * gain
            gl = math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
            gr = math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
            out[i0:end, 0] += seg * gl
            out[i0:end, 1] += seg * gr

        # 1. Punchy deep sub-kick (55-82Hz) driving the low-end energy without cluttering 300-4kHz speech
        kick_n = int(0.24 * sr)
        kt = np.arange(kick_n, dtype=np.float32) / sr
        kf = 88.0 * np.exp(-kt * 26.0) + 46.0
        kick = np.sin(2.0 * np.pi * np.cumsum(kf) / sr) * np.exp(-kt * 11.0) * np.minimum(1.0, kt / 0.003)

        # 2. Tight crisp off-beat hi-hat & rim-clap
        hat_n = int(0.055 * sr)
        ht = np.arange(hat_n, dtype=np.float32) / sr
        hat = (_pink_noise(hat_n, rng) - _lowpass_smooth(_pink_noise(hat_n, rng), 4)) * np.exp(-ht * 72.0)

        clap_n = int(0.11 * sr)
        ct = np.arange(clap_n, dtype=np.float32) / sr
        clap = _lowpass_smooth(rng.normal(0.0, 0.5, clap_n).astype(np.float32), 5) * np.exp(-ct * 32.0)

        # 3. Warm stereo minor-7th pluck stabs (Am7 -> Fmaj7 -> Dm7 -> Em7) tucked softly on the sides
        chords = [
            (220.0, 261.63, 329.63),
            (174.61, 220.0, 261.63),
            (146.83, 174.61, 220.0),
            (164.81, 196.0, 246.94),
        ]
        for bar in range(bars):
            b0 = bar * 4.0 * beat
            # Kick on 1, 'and' of 2, and 3.5
            for off, g in ((0.0, 0.42), (1.5, 0.30), (2.5, 0.36)):
                _mix_in(kick, b0 + off * beat, g, pan=0.0)
            # Soft clap on 2 and 4
            for off in (1.0, 3.0):
                _mix_in(clap, b0 + off * beat, 0.14, pan=0.18 if off == 1.0 else -0.18)
            # Crisp eighth hi-hats alternating slight L/R
            for eighth in range(8):
                _mix_in(
                    hat, b0 + eighth * 0.5 * beat, 0.075 if eighth % 2 else 0.045, pan=0.25 * (-1 if eighth % 2 else 1)
                )
            # Stereo warm Rhodes-like chord swell on beat 1 & 2.5
            chord_f = chords[bar % len(chords)]
            for off, p_side in ((0.0, -0.55), (2.5, 0.55)):
                sn = int(0.55 * sr)
                st = np.arange(sn, dtype=np.float32) / sr
                stab = sum(np.sin(2.0 * np.pi * f * st) for f in chord_f) / len(chord_f)
                stab *= np.exp(-st * 5.2) * np.minimum(1.0, st / 0.012)
                _mix_in(stab.astype(np.float32), b0 + off * beat, 0.13, pan=p_side)

        # Smooth loop edges
        edge = int(0.03 * sr)
        out[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
        out[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, None]
        return np.clip(out, -0.85, 0.85)

    def _lb_paper() -> np.ndarray:
        """Lightbox thermal receipt printer paper feed texture."""
        dur = 0.48
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        mech = np.sin(2.0 * np.pi * 165.0 * t) * 0.08 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 24.0 * t))
        feed = (_pink_noise(n, rng) - _lowpass_smooth(_pink_noise(n, rng), 10)) * 0.24
        env = np.minimum(1.0, t / 0.02) * np.minimum(1.0, (dur - t) / 0.06)
        return np.clip((mech + feed) * env, -0.7, 0.7).astype(np.float32)

    def _lb_pen() -> np.ndarray:
        """Lightbox smooth felt-tip marker/pen circle stroke."""
        dur = 0.40
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.4
        stroke = (_pink_noise(n, rng) - _lowpass_smooth(_pink_noise(n, rng), 8)) * 0.28 * env
        return np.clip(stroke, -0.7, 0.7).astype(np.float32)

    def _lb_label() -> np.ndarray:
        """Lightbox crisp editorial red highlight-bar sweep."""
        dur = 0.26
        n = int(sr * dur)
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        env = (np.sin(np.pi * t) ** 1.8).astype(np.float32)
        sig = _lowpass_smooth(_pink_noise(n, rng), 6) * env * 0.36
        return sig.astype(np.float32)

    def _lb_card() -> np.ndarray:
        """Lightbox subtle obsidian glass card shimmer pop."""
        dur = 0.22
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        body = np.sin(2.0 * np.pi * 520.0 * t) * np.exp(-t * 28.0) * 0.24
        overtone = np.sin(2.0 * np.pi * 1040.0 * t) * np.exp(-t * 40.0) * 0.14
        return (body + overtone).astype(np.float32)

    def _am_air_bloom() -> np.ndarray:
        """Amethyst breathy airy swell into a soft white-bloom poster cut."""
        dur = 0.56
        n = int(sr * dur)
        k = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        pk = 0.42
        env = np.where(k < pk, (k / pk) ** 2.2, ((1.0 - k) / (1.0 - pk)) ** 2.4).astype(np.float32)
        out = np.zeros((n, 2), dtype=np.float32)
        for ch in (0, 1):
            nz = _pink_noise(n, rng)
            hi = nz - _lowpass_smooth(nz, 12)
            mid = _lowpass_smooth(nz, 10)
            sig = (hi * 0.65 + mid * 0.35) * env
            peak = float(np.abs(sig).max()) + 1e-6
            out[:, ch] = (sig / peak) * 0.32
        return out

    def _am_shimmer() -> np.ndarray:
        """Amethyst crystalline bell shimmer for 3D violet glass glints."""
        dur = 1.45
        n = int(sr * dur)
        out = np.zeros((n, 2), dtype=np.float32)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        for idx, freq in enumerate((1174.7, 1760.0, 2349.3, 2637.0, 3520.0)):
            delay_s = idx * 0.032
            lt = np.maximum(0.0, t - delay_s)
            env = np.exp(-lt * 3.1) * np.minimum(1.0, lt / 0.08) * (t >= delay_s)
            sig = np.sin(2.0 * np.pi * freq * lt) * env * 0.11
            pan = -0.45 + 0.22 * idx
            out[:, 0] += sig * math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
            out[:, 1] += sig * math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
        return np.clip(out, -0.75, 0.75)

    def _am_boom() -> np.ndarray:
        """Amethyst deep calm cinematic sub-boom for violet stage reveal."""
        dur = 1.40
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        k = (t / dur) ** 0.5
        freqs = 108.0 * ((30.0 / 108.0) ** k)
        sub = np.sin(2.0 * np.pi * np.cumsum(freqs) / sr) * np.exp(-t * 2.6) * 0.62
        air = _lowpass_smooth(_pink_noise(n, rng), 24) * np.exp(-t * 8.5) * 0.22
        return np.clip(sub + air, -0.82, 0.82).astype(np.float32)

    def _am_pop() -> np.ndarray:
        """Amethyst crisp soft glass cursor click pop."""
        dur = 0.09
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freqs = 300.0 + 600.0 * (t / dur)
        sig = np.sin(2.0 * np.pi * np.cumsum(freqs) / sr) * np.exp(-t * 42.0) * np.minimum(1.0, t / 0.004)
        return (sig * 0.34).astype(np.float32)

    def _amethyst_ambient_bed() -> np.ndarray:
        """Calm 80 BPM stereo lavender ambient synth pad + felt plucks + heartbeat sub (from Amethyst mix.py)."""
        beat = 60.0 / 80.0
        bar_sec = beat * 4.0
        bars = 4
        dur = bar_sec * bars
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr
        out = np.zeros((n, 2), dtype=np.float32)
        chords = [
            (146.8, 220.0, 293.7, 349.2),
            (116.5, 233.1, 293.7, 349.2),
            (98.0, 196.0, 293.7, 392.0),
            (110.0, 220.0, 277.2, 329.6),
        ]
        pad = np.zeros(n, dtype=np.float32)
        for bi in range(bars):
            c = chords[bi % 4]
            s0 = bi * bar_sec
            env = np.clip((t - s0) / 0.85, 0.0, 1.0) * np.clip((s0 + bar_sec + 0.4 - t) / 0.85, 0.0, 1.0)
            for f in (*c, c[0] * 0.5):
                for det in (0.9968, 1.0, 1.0032):
                    pad += np.sin(2.0 * np.pi * f * det * t) * env * (0.14 if f > 250 else 0.22)
        pad = _lowpass_smooth(pad, 14) * (0.82 + 0.18 * np.sin(2.0 * np.pi * t / 5.1))
        pad_pk = float(np.abs(pad).max()) + 1e-6
        out[:, 0] += (pad / pad_pk) * 0.26
        out[:, 1] += (pad / pad_pk) * 0.26

        # Felt piano plucks on eighth notes panning gently L/R
        pat = (0, 2, 3, 1, 2, 3, 1, 2)
        pn = int(0.65 * sr)
        pt = np.arange(pn, dtype=np.float32) / sr
        k = 0
        while k * beat * 0.5 < dur - 0.1:
            start_s = k * beat * 0.5
            c = chords[int(start_s / bar_sec) % 4]
            f = c[pat[k % 8]] * (2.0 if k % 3 else 1.0)
            pluck = (
                np.sin(2.0 * np.pi * f * pt) * np.exp(-pt * 8.0)
                + 0.35 * np.sin(2.0 * np.pi * f * 2.0 * pt) * np.exp(-pt * 13.0)
            ) * np.minimum(1.0, pt / 0.005)
            i0 = int(start_s * sr)
            end = min(n, i0 + pn)
            seg = pluck[: end - i0] * (0.11 if k % 2 == 0 else 0.075)
            pan = 0.42 * (-1.0 if k % 2 else 1.0)
            out[i0:end, 0] += seg * math.sqrt(0.5 * (1.0 - pan))
            out[i0:end, 1] += seg * math.sqrt(0.5 * (1.0 + pan))
            k += 1

        # Gentle heartbeat sub on beat 1 & 'and' of 2
        sn = int(0.36 * sr)
        st = np.arange(sn, dtype=np.float32) / sr
        sfreq = 84.0 * ((44.0 / 84.0) ** (st / 0.36))
        sub_hit = np.sin(2.0 * np.pi * np.cumsum(sfreq) / sr) * np.exp(-st * 9.5) * np.minimum(1.0, st / 0.006)
        for bi in range(bars):
            for off, g in ((0.0, 0.22), (1.5, 0.13), (2.0, 0.17)):
                i0 = int((bi * bar_sec + off * beat) * sr)
                end = min(n, i0 + sn)
                if i0 < n:
                    out[i0:end, 0] += sub_hit[: end - i0] * g
                    out[i0:end, 1] += sub_hit[: end - i0] * g

        edge = int(0.04 * sr)
        out[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
        out[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, None]
        return np.clip(out, -0.82, 0.82)

    def _agency_swoosh_cut() -> np.ndarray:
        """Tight 0.21s stereo directional whip-swoosh for snappy commercial B-roll & graphic cuts."""
        dur = 0.21
        n = int(sr * dur)
        k = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        env = np.where(k < 0.42, (k / 0.42) ** 2.1, ((1.0 - k) / 0.58) ** 1.6).astype(np.float32)
        nz = _pink_noise(n, rng)
        body = _lowpass_smooth(nz, 7)
        air = nz - _lowpass_smooth(nz, 14)
        sig = (body * 0.95 + air * (0.35 + 0.65 * env)) * env
        pan = np.linspace(-0.72, 0.72, n, dtype=np.float32)
        th = (pan + 1.0) * (np.pi / 4.0)
        return np.stack([sig * np.cos(th), sig * np.sin(th)], axis=-1).astype(np.float32)

    def _agency_riser_hit() -> np.ndarray:
        """0.34s breathy commercial air-riser resolving into a tactile rounded UI pop."""
        dur = 0.34
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        k = t / dur
        rise_env = np.where(k < 0.78, (k / 0.78) ** 2.6, np.exp(-(k - 0.78) * 28.0)).astype(np.float32)
        air = (_pink_noise(n, rng) - _lowpass_smooth(_pink_noise(n, rng), 18)) * rise_env * 0.55
        pt = np.maximum(0.0, t - 0.255)
        pop = (
            np.sin(2.0 * np.pi * (460.0 * np.exp(-pt * 34.0) + 165.0) * pt)
            * np.exp(-pt * 52.0)
            * (t >= 0.255)
            * 0.85
        )
        return np.clip(air + pop, -0.95, 0.95).astype(np.float32)

    def _agency_sub_drop() -> np.ndarray:
        """Warm 0.32s commercial sub-bass impact hit for big kinetic headlines & hero reveals."""
        dur = 0.32
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freqs = 98.0 * np.exp(-t * 14.0) + 38.0
        sub = np.sin(2.0 * np.pi * np.cumsum(freqs) / sr) * np.exp(-t * 10.5) * np.minimum(1.0, t / 0.004)
        punch = _lowpass_smooth(_pink_noise(n, rng), 10) * np.exp(-t * 36.0) * 0.28
        return np.clip(sub * 0.85 + punch, -0.95, 0.95).astype(np.float32)

    vlog_sfx_dir = Path(__file__).resolve().parent.parent / "assets" / "vlog_edits" / "sfx"
    gym_sfx_dir = Path(__file__).resolve().parent.parent / "assets" / "gym_edits" / "sfx"

    catalog = {
        "whoosh_soft": _make_if_missing(sfx_dir / "whoosh_soft.wav", lambda: _air_whoosh(0.24, 0.80)),
        "whoosh_fast": _make_if_missing(sfx_dir / "whoosh_fast.wav", lambda: _air_whoosh(0.18, 1.0)),
        "pop_ui": _make_if_missing(sfx_dir / "pop_ui.wav", _soft_ui_tap),
        "stamp_slam": _make_if_missing(sfx_dir / "stamp_slam.wav", _soft_thump),
        "riser_tension": _make_if_missing(sfx_dir / "riser_tension.wav", _warm_swell),
        "shutter_click": _make_if_missing(sfx_dir / "shutter_click.wav", _micro_click),
        "paper_rip": _make_if_missing(sfx_dir / "paper_rip.wav", lambda: _air_whoosh(0.20, 0.9)),
        "glitch_zap": _make_if_missing(sfx_dir / "glitch_zap.wav", _micro_click),
        "cash_chime": _make_if_missing(sfx_dir / "cash_chime.wav", _warm_chime),
        "tick_countdown": _make_if_missing(sfx_dir / "tick_countdown.wav", _micro_click),
        "eclipse_whoosh": _make_if_missing(sfx_dir / "eclipse_whoosh.wav", _eclipse_whoosh),
        "eclipse_thump": _make_if_missing(sfx_dir / "eclipse_thump.wav", _soft_thump),
        "eclipse_bulb": _make_if_missing(sfx_dir / "eclipse_bulb.wav", _eclipse_bulb),
        "eclipse_ticks": _make_if_missing(sfx_dir / "eclipse_ticks.wav", _eclipse_ticks),
        "eclipse_riser": _make_if_missing(sfx_dir / "eclipse_riser.wav", _warm_swell),
        "eclipse_boom": _make_if_missing(sfx_dir / "eclipse_boom.wav", _eclipse_boom),
        "agency_ui_pop": _make_if_missing(sfx_dir / "agency_ui_pop.wav", _agency_ui_pop),
        "agency_keyboard_type": _make_if_missing(sfx_dir / "agency_keyboard_type.wav", _agency_keyboard_type),
        "agency_counter_ticks": _make_if_missing(sfx_dir / "agency_counter_ticks.wav", _agency_counter_ticks),
        "agency_cash_snap": _make_if_missing(sfx_dir / "agency_cash_snap.wav", _agency_cash_snap),
        "agency_pencil_write": _make_if_missing(sfx_dir / "agency_pencil_write.wav", _agency_pencil_write),
        "agency_clapper_snap": _make_if_missing(sfx_dir / "agency_clapper_snap.wav", _agency_clapper_snap),
        "agency_whoosh_zoom": _make_if_missing(sfx_dir / "agency_whoosh_zoom.wav", _eclipse_whoosh),
        "agency_swoosh_cut": _make_if_missing(sfx_dir / "agency_swoosh_cut.wav", _agency_swoosh_cut),
        "agency_riser_hit": _make_if_missing(sfx_dir / "agency_riser_hit.wav", _agency_riser_hit),
        "agency_sub_drop": _make_if_missing(sfx_dir / "agency_sub_drop.wav", _agency_sub_drop),
        "lb_paper": _make_if_missing(sfx_dir / "lb_paper.wav", _lb_paper),
        "lb_pen": _make_if_missing(sfx_dir / "lb_pen.wav", _lb_pen),
        "lb_label": _make_if_missing(sfx_dir / "lb_label.wav", _lb_label),
        "lb_card": _make_if_missing(sfx_dir / "lb_card.wav", _lb_card),
        "am_air_bloom": _make_if_missing(sfx_dir / "am_air_bloom.wav", _am_air_bloom),
        "am_shimmer": _make_if_missing(sfx_dir / "am_shimmer.wav", _am_shimmer),
        "am_boom": _make_if_missing(sfx_dir / "am_boom.wav", _am_boom),
        "am_pop": _make_if_missing(sfx_dir / "am_pop.wav", _am_pop),
        "minimal_pulse_bed": _make_if_missing(music_dir / "minimal_pulse_bed.wav", _music_bed, target_peak=0.62),
        "agency_groove_bed": _make_if_missing(
            music_dir / "agency_groove_bed.wav", _agency_groove_bed, target_peak=0.72
        ),
        "amethyst_ambient_bed": _make_if_missing(
            music_dir / "amethyst_ambient_bed.wav", _amethyst_ambient_bed, target_peak=0.66
        ),
    }
    # Register all 10 authentic author-recorded Vlog Edits camera/shutter/flash/whip/sub WAV SFX
    for vl_name in (
        "shutter_1",
        "shutter_2",
        "shutter_3",
        "shutter_4",
        "flash",
        "glitch",
        "whip",
        "sub",
        "tick",
        "beep",
    ):
        vp = vlog_sfx_dir / f"{vl_name}.wav"
        if vp.is_file():
            catalog[f"vl_{vl_name}"] = vp
    # Register author-recorded Gym Edits static/flicker WAV SFX
    gy_static = gym_sfx_dir / "static.wav"
    if gy_static.is_file():
        catalog["gy_static"] = gy_static
    return catalog


@dataclass(frozen=True)
class BrollAudioOverlay:
    """Built-in sound from a B-roll overlay mixed softly and sidechain-ducked under main A-roll dialogue."""

    file_path: Path
    timeline_start_sec: float
    duration_sec: float
    source_start_sec: float = 0.0
    gain_db: float = -16.0


def mix_composition_audio(
    video_with_dialogue_path: Path,
    audio_mix: AudioMixConfig,
    output_video_path: Path,
    *,
    sfx_root: Path | None = None,
    broll_audio_overlays: list[BrollAudioOverlay] | None = None,
) -> Path:
    """Mix dialogue + sparse Foley SFX + sidechain-ducked B-roll SFX + speech-ducked music bed onto rendered video."""
    catalog = ensure_starter_sfx_library(sfx_root)
    probe = probe_media(video_with_dialogue_path)
    duration = probe.duration_sec

    music_path = catalog.get(audio_mix.music_track_id) if audio_mix.music_track_id else None

    # Deduplicate tight double-fires (>= 0.62s apart) while keeping EVERY commercial cut, pop, whoosh & tick audible!
    sorted_sfx = sorted(
        (
            ev
            for ev in audio_mix.sfx_events
            if ev.sfx_id in catalog and 0.05 <= ev.timestamp_sec <= max(0.05, duration - 0.15)
        ),
        key=lambda x: x.timestamp_sec,
    )
    valid_sfx: list[tuple] = []
    last_sfx_sec = -10.0
    for ev in sorted_sfx:
        if ev.timestamp_sec - last_sfx_sec < 0.62:
            continue
        safe_gain = min(-6.5, max(-17.5, float(ev.gain_db)))
        valid_sfx.append((ev.model_copy(update={"gain_db": safe_gain}), catalog[ev.sfx_id]))
        last_sfx_sec = ev.timestamp_sec

    valid_broll_audio: list[BrollAudioOverlay] = []
    for br in broll_audio_overlays or []:
        if not br.file_path.is_file() or br.duration_sec <= 0.1:
            continue
        try:
            if not probe_media(br.file_path).has_audio:
                continue
        except Exception:  # noqa: BLE001
            continue
        valid_broll_audio.append(br)

    # Fast path: no music, no SFX, and no ducked B-roll audio -> copy video & normalize dialogue only
    # CRITICAL: FFmpeg `alimiter` defaults to `level=enabled` (auto-makeup back to 0 dBFS!), which causes
    # AAC inter-sample True Peak clipping (+1.2 dBFS). Always pass `level=disabled` + `limit=0.84` (-1.51 dBFS).
    eff_lufs = max(-14.5, min(-13.2, float(audio_mix.target_lufs or -14.0)))
    if not music_path and not valid_sfx and not valid_broll_audio:
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(video_with_dialogue_path),
                "-c:v",
                "copy",
                "-af",
                (
                    f"loudnorm=I={eff_lufs:.1f}:TP=-1.8:LRA=9,"
                    "alimiter=level_in=1:level_out=1:limit=0.84:attack=3:release=40:level=disabled"
                ),
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-ar",
                "48000",
                "-movflags",
                "+faststart",
                str(output_video_path),
            ]
        )
        return output_video_path

    input_args: list[str] = ["-i", str(video_with_dialogue_path)]
    filter_parts: list[str] = []

    sc_consumers = (1 if music_path else 0) + len(valid_broll_audio)
    if sc_consumers > 0:
        sc_labels = [f"[dlg_sc_{i}]" for i in range(sc_consumers)]
        filter_parts.append(
            f"[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"asplit={1 + sc_consumers}[dlg_mix]{''.join(sc_labels)}"
        )
    else:
        sc_labels = []
        filter_parts.append("[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[dlg_mix]")

    mix_labels = ["[dlg_mix]"]
    next_input_idx = 1
    next_sc_idx = 0

    # Keep modern commercial groove bed audibly pulsing beneath voice & smoothly sidechain-ducked during speech
    if music_path:
        input_args.extend(["-stream_loop", "-1", "-i", str(music_path)])
        m_idx = next_input_idx
        next_input_idx += 1
        sc_lbl = sc_labels[next_sc_idx]
        next_sc_idx += 1
        safe_bed_db = min(-15.5, max(-24.0, float(audio_mix.music_base_db)))
        ratio = max(3.2, min(6.5, abs(audio_mix.duck_under_speech_db) / 3.2 + 2.2))
        filter_parts.append(
            f"[{m_idx}:a]atrim=0:{duration:.4f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={safe_bed_db:.1f}dB[mus_raw]"
        )
        filter_parts.append(
            f"[mus_raw]{sc_lbl}sidechaincompress="
            f"threshold=0.022:ratio={ratio:.1f}:attack={min(45, int(audio_mix.duck_attack_ms))}:"
            f"release={max(220, int(audio_mix.duck_release_ms))}:makeup=1[mus_ducked]"
        )
        mix_labels.append("[mus_ducked]")

    # Mix built-in B-roll ambient/SFX tracks underneath A-roll speech (sidechain-ducked so voice always stays louder!)
    for b_i, br in enumerate(valid_broll_audio):
        input_args.extend(["-i", str(br.file_path)])
        b_idx = next_input_idx
        next_input_idx += 1
        sc_lbl = sc_labels[next_sc_idx]
        next_sc_idx += 1
        delay_ms = max(0, int(round(br.timeline_start_sec * 1000.0)))
        src_st = max(0.0, float(br.source_start_sec))
        src_en = src_st + max(0.1, float(br.duration_sec))
        safe_br_db = min(-10.0, max(-30.0, float(br.gain_db)))
        raw_lbl = f"[br_raw_{b_i}]"
        duck_lbl = f"[br_duck_{b_i}]"
        filter_parts.append(
            f"[{b_idx}:a]atrim={src_st:.3f}:{src_en:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=0.08,afade=t=out:st={max(0.0, br.duration_sec - 0.08):.3f}:d=0.08,"
            f"volume={safe_br_db:.1f}dB,adelay={delay_ms}:all=1,"
            f"apad,atrim=0:{duration:.4f},asetpts=PTS-STARTPTS{raw_lbl}"
        )
        filter_parts.append(
            f"{raw_lbl}{sc_lbl}sidechaincompress=threshold=0.02:ratio=6.0:attack=60:release=260:makeup=1{duck_lbl}"
        )
        mix_labels.append(duck_lbl)

    for idx, (ev, sfx_path) in enumerate(valid_sfx):
        input_args.extend(["-i", str(sfx_path)])
        s_idx = next_input_idx
        next_input_idx += 1
        delay_ms = max(0, int(round(ev.timestamp_sec * 1000.0)))
        label = f"[sfx_{idx}]"
        filter_parts.append(
            f"[{s_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={ev.gain_db:.1f}dB,adelay={delay_ms}:all=1,"
            f"apad,atrim=0:{duration:.4f},asetpts=PTS-STARTPTS{label}"
        )
        mix_labels.append(label)

    inputs_str = "".join(mix_labels)
    # Broadcast mobile Reels/Shorts loudness: punchy -14.0 LUFS with hard true-peak protection
    # (`level=disabled` prevents FFmpeg alimiter auto-makeup gain from pushing AAC true peak > 0 dBFS!)
    filter_parts.append(
        f"{inputs_str}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2:normalize=0,"
        f"loudnorm=I={eff_lufs:.1f}:TP=-1.8:LRA=9,"
        "alimiter=level_in=1:level_out=1:limit=0.84:attack=3:release=40:level=disabled[aout]"
    )

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-y",
            *input_args,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]
    )
    return output_video_path
