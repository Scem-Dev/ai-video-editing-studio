"""Pure-NumPy music BPM, beat grid, downbeat, and bass-drop detector (ported from Vlog Edits MIT `song.py`).

Runs completely locally with zero extra dependencies (`numpy` + `ffmpeg` only, no `librosa`).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
NF = 1024
FR = SR / HOP


@dataclass(frozen=True)
class BeatAnalysisResult:
    duration_sec: float
    bpm: float
    beat_interval_sec: float
    beats: list[float]
    downbeats: list[float]
    drops: list[dict[str, float]]
    recommended_start_sec: float
    recommended_drop_in_edit_sec: float


def _read_mono_pcm(audio_path: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-vn",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _stft_mag(y: np.ndarray) -> np.ndarray:
    win = np.hanning(NF).astype(np.float32)
    n = max(1, 1 + (len(y) - NF) // HOP)
    padded = y if len(y) >= NF + (n - 1) * HOP else np.pad(y, (0, NF + (n - 1) * HOP - len(y)))
    idx = np.arange(NF)[None, :] + HOP * np.arange(n)[:, None]
    out = np.empty((n, NF // 2 + 1), dtype=np.float32)
    for a in range(0, n, 4096):
        out[a : a + 4096] = np.abs(np.fft.rfft(padded[idx[a : a + 4096]] * win, axis=1))
    return out


def analyze_audio_beats(
    audio_path: Path,
    *,
    target_length_sec: float = 18.0,
    intro_before_drop_sec: float = 2.6,
) -> BeatAnalysisResult:
    """Detect tempo (BPM), beat timestamps, downbeats, bass drops, and best edit window."""
    y = _read_mono_pcm(audio_path)
    dur = len(y) / float(SR)
    if dur < 1.0:
        return BeatAnalysisResult(
            duration_sec=round(dur, 3),
            bpm=120.0,
            beat_interval_sec=0.5,
            beats=[],
            downbeats=[],
            drops=[],
            recommended_start_sec=0.0,
            recommended_drop_in_edit_sec=min(intro_before_drop_sec, dur * 0.3),
        )

    spec = np.log1p(30.0 * _stft_mag(y))
    freqs = np.fft.rfftfreq(NF, 1.0 / SR)
    flux = np.maximum(0.0, np.diff(spec, axis=0, prepend=spec[:1]))
    env = flux.sum(axis=1)
    low = flux[:, freqs < 160.0].sum(axis=1)

    def _norm(arr: np.ndarray) -> np.ndarray:
        k = max(3, int(FR))
        arr = arr - np.convolve(arr, np.ones(k) / k, mode="same")
        arr = np.maximum(0.0, arr)
        return arr / (float(arr.max()) + 1e-9)

    env, low = _norm(env), _norm(low)
    n = len(env)
    yy = np.r_[y, np.zeros(n * HOP + NF, dtype=np.float32)][: n * HOP].reshape(n, HOP).astype(np.float64)
    rms = np.sqrt(np.convolve((yy**2).mean(axis=1), np.ones(8) / 8.0, mode="same"))
    lowe = np.convolve(spec[:, freqs < 160.0].mean(axis=1), np.ones(16) / 16.0, mode="same")

    # Coarse BPM via autocorrelation with log-Gaussian prior around 118 BPM
    e_seg = env[: int(FR * 180)] - env[: int(FR * 180)].mean()
    fft_e = np.fft.rfft(e_seg, 2 * len(e_seg))
    ac = np.fft.irfft(fft_e * np.conj(fft_e))[: len(e_seg)]
    lags = np.arange(len(ac))
    bpm_grid = 60.0 * FR / np.maximum(lags, 1)
    ok = (bpm_grid >= 60.0) & (bpm_grid <= 200.0)
    prior = np.exp(-0.5 * (np.log2(np.maximum(bpm_grid, 1.0) / 118.0) / 0.9) ** 2)
    score = np.where(ok, ac * prior, -np.inf)
    lag = int(np.argmax(score))
    if 1 <= lag < len(ac) - 1:
        a_v, b_v, c_v = ac[lag - 1], ac[lag], ac[lag + 1]
        lag = lag + 0.5 * (a_v - c_v) / (a_v - 2.0 * b_v + c_v + 1e-9)
    bpm = 60.0 * FR / max(1.0, float(lag))

    # Fine BPM comb search
    e2 = env + low
    best_sc, best_bpm = -1.0, bpm
    for cand in np.arange(bpm * 0.975, bpm * 1.025, 0.05):
        per = FR * 60.0 / cand
        if per < 2.0 or len(e2) <= per:
            continue
        ks = np.arange(int((len(e2) - per) / per))
        sc = max(float(e2[(o + per * ks).astype(int)].sum()) for o in np.arange(0.0, per, 1.0))
        if sc > best_sc:
            best_sc, best_bpm = sc, float(cand)
    bpm = best_bpm
    period = FR * 60.0 / bpm

    # Phase-locked beat tracking
    best_ph_sc, ph = -1.0, 0.0
    for o in np.arange(0.0, period, 0.5):
        idx = (o + period * np.arange(int((n - o) / period))).astype(int)
        s = float(e2[idx].sum()) if len(idx) else 0.0
        if s > best_ph_sc:
            best_ph_sc, ph = s, float(o)
    beats_f: list[float] = []
    t_cur = ph
    win_r = max(1, int(period * 0.1))
    while t_cur < n - 1:
        a_i, b_i = max(0, int(t_cur) - win_r), min(n, int(t_cur) + win_r + 1)
        k_i = a_i + int(np.argmax(e2[a_i:b_i])) if e2[a_i:b_i].max() > 0.15 else int(round(t_cur))
        beats_f.append(0.7 * t_cur + 0.3 * k_i)
        t_cur = beats_f[-1] + period
    beats = np.array(beats_f, dtype=np.float64) / FR
    beat_sec = 60.0 / bpm

    bi = np.clip((beats * FR).astype(int), 0, len(low) - 1) if len(beats) else np.array([], dtype=int)
    down_phase = (
        int(np.argmax([float(low[bi[p::4]].mean()) if len(bi[p::4]) else 0.0 for p in range(4)])) if len(bi) else 0
    )
    downs = beats[down_phase::4]

    def _at(arr: np.ndarray, ts: np.ndarray) -> np.ndarray:
        return arr[np.clip((np.asarray(ts) * FR).astype(int), 0, len(arr) - 1)]

    e_beat = _at(rms, beats) if len(beats) else np.zeros(1)
    b_beat = _at(lowe, beats) if len(beats) else np.zeros(1)
    en = (e_beat / (float(e_beat.max()) + 1e-9)) * 0.6 + (b_beat - float(b_beat.min())) / (
        float(b_beat.max() - b_beat.min()) + 1e-9
    ) * 0.4

    def _win(t0: float, t1: float) -> float:
        m = (beats >= t0) & (beats < t1)
        return float(en[m].mean()) if m.any() else 0.0

    drops: list[dict[str, float]] = []
    for d in downs:
        if d < 1.5 or d > max(2.0, dur - 2.0):
            continue
        before = _win(float(d) - 4.0 * beat_sec, float(d))
        after = _win(float(d), float(d) + 8.0 * beat_sec)
        kick = float(_at(low, np.array([d]))[0])
        drops.append({"t": round(float(d), 3), "score": round((after - before) * 2.0 + after + 0.3 * kick, 3)})
    drops.sort(key=lambda item: -item["score"])

    k_intro = max(2, int(round(intro_before_drop_sec / max(0.1, beat_sec))))
    rec_start = 0.0
    rec_drop = min(intro_before_drop_sec, dur * 0.4)
    for d_item in drops[:12]:
        s = d_item["t"] - k_intro * beat_sec
        if s >= 0.0 and s + min(target_length_sec, dur) <= dur:
            rec_start = round(s, 3)
            rec_drop = round(d_item["t"] - s, 3)
            break

    return BeatAnalysisResult(
        duration_sec=round(dur, 3),
        bpm=round(bpm, 2),
        beat_interval_sec=round(beat_sec, 4),
        beats=[round(float(b), 3) for b in beats],
        downbeats=[round(float(d), 3) for d in downs],
        drops=drops[:10],
        recommended_start_sec=rec_start,
        recommended_drop_in_edit_sec=rec_drop,
    )
