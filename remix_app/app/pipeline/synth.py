"""Render arrangement events to audio with a small numpy synthesizer.

No external synth (fluidsynth/soundfonts) is required: drums are synthesized
from noise/sine, and pitched parts from classic waveforms with simple
envelopes and filtering.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter

from .arrange import Event
from .styles import Style

SR = 22050


def _midi_to_hz(p: int) -> float:
    return 440.0 * 2 ** ((p - 69) / 12.0)


def _env(n: int, attack: float, release: float, sr: int = SR) -> np.ndarray:
    a = max(1, int(attack * sr))
    r = max(1, int(release * sr))
    env = np.ones(n)
    env[:min(a, n)] = np.linspace(0, 1, min(a, n))
    if r < n:
        env[n - r:] *= np.linspace(1, 0, r)
    else:
        env *= np.linspace(1, 0, n)
    return env


def _lowpass(x: np.ndarray, cutoff: float, sr: int = SR) -> np.ndarray:
    cutoff = min(cutoff, sr / 2 - 100)
    b, a = butter(2, cutoff / (sr / 2), btype="low")
    return lfilter(b, a, x)


def _highpass(x: np.ndarray, cutoff: float, sr: int = SR) -> np.ndarray:
    b, a = butter(2, cutoff / (sr / 2), btype="high")
    return lfilter(b, a, x)


def _osc(wave: str, freq: float, n: int, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    ph = (freq * t) % 1.0
    if wave == "saw":
        return 2 * ph - 1
    if wave == "square":
        return np.where(ph < 0.5, 1.0, -1.0)
    if wave == "triangle":
        return 4 * np.abs(ph - 0.5) - 1
    if wave == "epiano":
        x = np.sin(2 * np.pi * freq * t)
        x += 0.4 * np.sin(2 * np.pi * freq * 2 * t) * np.exp(-t * 6)
        x += 0.15 * np.sin(2 * np.pi * freq * 4 * t) * np.exp(-t * 10)
        return x * np.exp(-t * 1.5)
    return np.sin(2 * np.pi * freq * t)


_rng = np.random.default_rng(7)


def _drum(inst: str, vel: float, sr: int = SR) -> np.ndarray:
    if inst == "kick":
        n = int(0.25 * sr)
        t = np.arange(n) / sr
        f = 110 * np.exp(-t * 18) + 45
        x = np.sin(2 * np.pi * np.cumsum(f) / sr)
        x += 0.3 * _rng.standard_normal(n) * np.exp(-t * 120)  # click
        return x * np.exp(-t * 9) * vel
    if inst == "snare":
        n = int(0.2 * sr)
        t = np.arange(n) / sr
        x = _highpass(_rng.standard_normal(n), 1500) * np.exp(-t * 25)
        x += 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 35)
        return x * vel
    if inst == "hat":
        n = int(0.06 * sr)
        t = np.arange(n) / sr
        return _highpass(_rng.standard_normal(n), 6000) * np.exp(-t * 70) * vel * 0.7
    if inst == "ohat":
        n = int(0.3 * sr)
        t = np.arange(n) / sr
        return _highpass(_rng.standard_normal(n), 6000) * np.exp(-t * 12) * vel * 0.6
    if inst == "ride":
        n = int(0.7 * sr)
        t = np.arange(n) / sr
        x = _highpass(_rng.standard_normal(n), 4000) * np.exp(-t * 5)
        x += 0.2 * np.sin(2 * np.pi * 5200 * t) * np.exp(-t * 4)
        return x * vel * 0.5
    return np.zeros(1)


def render(events: list[Event], duration: float, style: Style,
           sr: int = SR) -> np.ndarray:
    n_total = int(duration * sr) + sr
    out = np.zeros(n_total)

    pad_cut = 800 + style.brightness * 6000
    bass_cut = 400 + style.brightness * 1200

    for e in events:
        i0 = int(e.time * sr)
        if e.inst in ("kick", "snare", "hat", "ohat", "ride"):
            sig = _drum(e.inst, e.vel)
        elif e.inst == "bass":
            n = int(max(0.05, e.dur) * sr)
            sig = _osc(style.bass_wave, _midi_to_hz(e.pitch), n)
            sig = _lowpass(sig, bass_cut) * _env(n, 0.005, 0.05) * e.vel
        else:  # chord
            n = int(max(0.05, e.dur) * sr)
            sig = _osc(style.chord_wave, _midi_to_hz(e.pitch), n)
            if style.chord_wave != "epiano":
                sig = _lowpass(sig, pad_cut)
            sig = sig * _env(n, 0.01 if "stab" in style.chord_pattern else 0.04,
                             0.08) * e.vel * 0.5
        i1 = min(n_total, i0 + len(sig))
        if i1 > i0:
            out[i0:i1] += sig[:i1 - i0]

    peak = np.max(np.abs(out))
    if peak > 0:
        out = out / peak * 0.7
    return out[:int(duration * sr)]
