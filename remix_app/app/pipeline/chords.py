"""Chord progression estimation.

Beat-synchronous chroma is matched against major / minor / dominant-7th
templates, then smoothed so the progression changes at musically plausible
points (per half-bar by default).
"""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# quality -> (suffix, chord tones as semitone offsets from the root)
QUALITIES = {
    "maj": ("", (0, 4, 7)),
    "min": ("m", (0, 3, 7)),
    "7": ("7", (0, 4, 7, 10)),
}


@dataclass
class ChordSpan:
    start: float        # seconds
    end: float          # seconds
    root: int           # 0-11 (C=0)
    quality: str        # key of QUALITIES
    label: str          # e.g. "Am", "G7"

    @property
    def tones(self) -> tuple[int, ...]:
        return tuple((self.root + o) % 12 for o in QUALITIES[self.quality][1])


def _templates() -> tuple[np.ndarray, list[tuple[int, str]]]:
    rows, meta = [], []
    for root in range(12):
        for q, (_, offsets) in QUALITIES.items():
            v = np.zeros(12)
            for k, off in enumerate(offsets):
                v[(root + off) % 12] = 1.0 if k else 1.5  # weight the root
            rows.append(v / np.linalg.norm(v))
            meta.append((root, q))
    return np.array(rows), meta


def analyze(audio_path: str, sr: int = 22050) -> dict:
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    duration = float(len(y)) / sr

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    tempo = float(np.atleast_1d(tempo)[0]) or 120.0
    if len(beats) < 8:  # beat tracker failed; lay down a grid
        beats = np.arange(0.0, duration, 60.0 / tempo)

    y_harm = librosa.effects.harmonic(y, margin=4)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    beat_frames = librosa.time_to_frames(beats, sr=sr)
    beat_chroma = librosa.util.sync(chroma, beat_frames, aggregate=np.median)

    templates, meta = _templates()
    spans: list[ChordSpan] = []
    step = 2  # decide a chord every 2 beats (half a 4/4 bar)
    n = beat_chroma.shape[1]
    for i in range(0, n, step):
        seg = beat_chroma[:, i:i + step].mean(axis=1)
        norm = np.linalg.norm(seg)
        if norm < 1e-6:
            continue
        root, q = meta[int(np.argmax(templates @ (seg / norm)))]
        t0 = beats[i] if i < len(beats) else duration
        t1 = beats[i + step] if i + step < len(beats) else duration
        if t1 <= t0:
            continue
        label = NOTE_NAMES[root] + QUALITIES[q][0]
        if spans and spans[-1].label == label:
            spans[-1].end = t1  # merge repeats
        else:
            spans.append(ChordSpan(t0, t1, root, q, label))

    if not spans:  # degenerate input: stay on C
        spans = [ChordSpan(0.0, duration, 0, "maj", "C")]
    spans[0].start = 0.0
    spans[-1].end = duration

    # estimate key from the most common chord roots (weighted by duration)
    weights = np.zeros(12)
    for s in spans:
        weights[s.root] += s.end - s.start
    key_root = int(np.argmax(weights))

    return {
        "tempo": tempo,
        "beats": [float(b) for b in beats],
        "duration": duration,
        "key": NOTE_NAMES[key_root],
        "spans": spans,
        "progression": [s.label for s in spans],
    }
