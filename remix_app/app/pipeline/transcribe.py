"""Audio -> MIDI transcription.

Uses Spotify's basic-pitch model when available (best quality), otherwise
falls back to a librosa CQT-based multi-pitch transcription that is good
enough to expose the harmonic content of the track.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import librosa
import numpy as np

SR = 22050


@dataclass
class Note:
    start: float   # seconds
    end: float     # seconds
    pitch: int     # MIDI note number
    velocity: int  # 1-127


def _try_basic_pitch(audio_path: str) -> list[Note] | None:
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict
    except Exception:
        return None
    try:
        _, _, note_events = predict(audio_path, ICASSP_2022_MODEL_PATH)
    except Exception:
        return None
    notes = [
        Note(start=float(s), end=float(e), pitch=int(p),
             velocity=max(1, min(127, int(a * 127))))
        for (s, e, p, a, _) in note_events
    ]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _cqt_transcribe(y: np.ndarray, sr: int) -> list[Note]:
    """Simple polyphonic transcription: threshold a harmonic CQT and turn
    contiguous active time-frequency runs into note events."""
    hop = 512
    fmin = librosa.note_to_hz("C2")  # MIDI 36
    n_bins = 60                      # C2..B6
    y_harm = librosa.effects.harmonic(y, margin=4)
    C = np.abs(librosa.cqt(y_harm, sr=sr, hop_length=hop, fmin=fmin,
                           n_bins=n_bins, bins_per_octave=12))
    C_db = librosa.amplitude_to_db(C, ref=np.max)

    frame_t = hop / sr
    min_frames = max(2, int(0.09 / frame_t))  # ignore blips < ~90ms
    active = C_db > -25.0                      # within 25dB of the peak

    notes: list[Note] = []
    for b in range(n_bins):
        row = active[b]
        i = 0
        while i < len(row):
            if not row[i]:
                i += 1
                continue
            j = i
            while j < len(row) and row[j]:
                j += 1
            if j - i >= min_frames:
                seg = C_db[b, i:j]
                vel = int(np.interp(float(seg.max()), [-25.0, 0.0], [40, 112]))
                notes.append(Note(start=i * frame_t, end=j * frame_t,
                                  pitch=36 + b, velocity=vel))
            i = j
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def transcribe(audio_path: str) -> tuple[list[Note], str]:
    """Returns (notes, method_name)."""
    if os.environ.get("REMIX_DISABLE_BASIC_PITCH") != "1":
        notes = _try_basic_pitch(audio_path)
        if notes:
            return notes, "basic-pitch"
    y, sr = librosa.load(audio_path, sr=SR, mono=True)
    return _cqt_transcribe(y, sr), "librosa-cqt"


def notes_to_midi(notes: list[Note], path: str, tempo_bpm: float = 120.0) -> None:
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm)))

    def to_ticks(sec: float) -> int:
        return int(round(sec * tempo_bpm / 60.0 * 480))

    events = []
    for n in notes:
        events.append((to_ticks(n.start), 1, "note_on", n.pitch, n.velocity))
        events.append((to_ticks(n.end), 0, "note_off", n.pitch, 0))
    events.sort(key=lambda e: (e[0], e[1]))

    prev = 0
    for tick, _, kind, pitch, vel in events:
        track.append(mido.Message(kind, note=pitch, velocity=vel,
                                  time=tick - prev))
        prev = tick
    mid.save(path)
