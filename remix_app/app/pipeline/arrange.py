"""Generate the backing-track ("oke") events from chords + style.

Everything is laid out on the beat grid detected from the original audio,
so the generated accompaniment stays in sync with the source when mixed.
Times are in *original-audio* seconds; the caller rescales when the style
asks for a tempo change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chords import ChordSpan
from .styles import Style


@dataclass
class Event:
    time: float       # seconds
    dur: float        # seconds
    inst: str         # kick|snare|hat|ohat|ride|bass|chord
    pitch: int        # MIDI note (ignored for drums)
    vel: float        # 0..1


# drum patterns on a 16-step grid: inst -> [(step, velocity)]
_DRUMS: dict[str, dict[str, list[tuple[int, float]]]] = {
    "four_on_floor": {
        "kick": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
        "snare": [(4, 0.9), (12, 0.9)],
        "hat": [(2, 0.7), (6, 0.7), (10, 0.7), (14, 0.7)],
    },
    "boom_bap": {
        "kick": [(0, 1.0), (7, 0.8), (10, 0.9)],
        "snare": [(4, 0.9), (12, 0.9)],
        "hat": [(0, 0.5), (2, 0.6), (4, 0.5), (6, 0.6),
                (8, 0.5), (10, 0.6), (12, 0.5), (14, 0.6)],
    },
    "rock": {
        "kick": [(0, 1.0), (6, 0.8), (8, 1.0)],
        "snare": [(4, 1.0), (12, 1.0)],
        "hat": [(i, 0.7 if i % 4 else 0.85) for i in range(0, 16, 2)],
    },
    "pop": {
        "kick": [(0, 1.0), (8, 1.0), (11, 0.6)],
        "snare": [(4, 0.9), (12, 0.9)],
        "hat": [(i, 0.6) for i in range(0, 16, 2)],
    },
    "jazz_ride": {
        "ride": [(0, 0.8), (4, 0.7), (6, 0.5), (8, 0.8), (12, 0.7), (14, 0.5)],
        "hat": [(4, 0.5), (12, 0.5)],
        "kick": [(0, 0.4), (8, 0.35)],
    },
    "bossa": {
        "kick": [(0, 0.8), (6, 0.6), (8, 0.8), (14, 0.6)],
        "hat": [(i, 0.5) for i in range(0, 16, 2)],
        "snare": [(3, 0.4), (6, 0.4), (10, 0.4), (13, 0.4)],  # clave-ish rim
    },
    "one_drop": {
        "kick": [(8, 1.0)],
        "snare": [(8, 0.8)],
        "hat": [(i, 0.55) for i in range(0, 16, 2)],
    },
    "funk": {
        "kick": [(0, 1.0), (3, 0.7), (10, 0.9)],
        "snare": [(4, 1.0), (7, 0.4), (12, 1.0), (15, 0.35)],
        "hat": [(i, 0.65 if i % 2 else 0.5) for i in range(16)],
    },
    "ballad": {
        "kick": [(0, 0.8), (8, 0.8)],
        "snare": [(12, 0.6)],
        "hat": [(0, 0.4), (4, 0.4), (8, 0.4), (12, 0.4)],
    },
}


class _Grid:
    """Maps fractional beat indices to seconds via the detected beat times."""

    def __init__(self, beats: list[float], duration: float):
        b = list(beats)
        if len(b) < 2:
            b = [0.0, duration or 1.0]
        # extrapolate one beat past the end so intervals stay defined
        b.append(b[-1] + (b[-1] - b[-2]))
        self.beats = np.array(b)
        self.duration = duration

    def time(self, beat: float) -> float:
        i = int(beat)
        frac = beat - i
        if i >= len(self.beats) - 1:
            return float(self.beats[-1])
        return float(self.beats[i] + frac * (self.beats[i + 1] - self.beats[i]))

    @property
    def n_beats(self) -> int:
        return len(self.beats) - 1


def _chord_at(spans: list[ChordSpan], t: float) -> ChordSpan:
    for s in spans:
        if s.start <= t < s.end:
            return s
    return spans[-1]


def _voicing(span: ChordSpan, seventh: bool, low: int = 48) -> list[int]:
    tones = list(span.tones)
    if seventh and len(tones) == 3:
        # add a 7th: minor7 on minor chords, major-ish dom7 colour otherwise
        tones.append((span.root + (10 if span.quality in ("min", "7") else 11)) % 12)
    pitches = []
    for k, t in enumerate(tones):
        p = low + ((t - low) % 12)
        if k and pitches and p <= pitches[-1]:
            p += 12
        pitches.append(p)
    return pitches


def _bass_root(span: ChordSpan) -> int:
    return 36 + ((span.root - 36) % 12)  # around C2..B2


def arrange(spans: list[ChordSpan], beats: list[float], duration: float,
            style: Style) -> list[Event]:
    grid = _Grid(beats, duration)
    events: list[Event] = []
    drums = _DRUMS.get(style.drum_pattern, _DRUMS["pop"])

    def step_time(bar_start_beat: int, step: int) -> float:
        beat = bar_start_beat + step / 4.0
        t = grid.time(beat)
        if style.swing and step % 2 == 1:  # delay off-16ths
            nxt = grid.time(bar_start_beat + (step + 1) / 4.0)
            t += (nxt - t) * style.swing * 0.5
        return t

    n_bars = max(1, grid.n_beats // 4)
    for bar in range(n_bars):
        b0 = bar * 4
        bar_t0 = grid.time(b0)
        if bar_t0 >= duration:
            break
        sixteenth = max(0.02, (grid.time(b0 + 4) - bar_t0) / 16.0)

        # --- drums ---
        for inst, hits in drums.items():
            for step, vel in hits:
                t = step_time(b0, step)
                if t < duration:
                    events.append(Event(t, sixteenth, inst, 0,
                                        vel * style.drum_energy))

        # --- bass ---
        span = _chord_at(spans, bar_t0)
        root = _bass_root(span)
        bp = style.bass_pattern
        if bp == "roots":
            for step in (0, 8):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                events.append(Event(t, sixteenth * 7, "bass", _bass_root(sp), 0.85))
        elif bp == "eighth_roots":
            for step in range(0, 16, 2):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                events.append(Event(t, sixteenth * 1.8, "bass", _bass_root(sp),
                                    0.8 if step % 4 == 0 else 0.65))
        elif bp == "octave":
            for step in range(0, 16, 2):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                p = _bass_root(sp) + (12 if (step // 2) % 2 else 0)
                events.append(Event(t, sixteenth * 1.8, "bass", p, 0.7))
        elif bp == "offbeat":
            for step in (2, 6, 10, 14):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                events.append(Event(t, sixteenth * 1.8, "bass", _bass_root(sp), 0.85))
        elif bp == "walking":
            tones = _voicing(span, False, low=36)
            walk = [tones[0], tones[1 % len(tones)], tones[2 % len(tones)],
                    tones[0] + 2]
            for k, step in enumerate((0, 4, 8, 12)):
                t = step_time(b0, step)
                events.append(Event(t, sixteenth * 3.6, "bass",
                                    36 + (walk[k] % 12), 0.7))
        elif bp == "funk":
            for step, octv, vel in ((0, 0, 0.95), (3, 0, 0.6), (6, 1, 0.7),
                                    (8, 0, 0.9), (11, 0, 0.6), (14, 1, 0.7)):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                events.append(Event(t, sixteenth * 1.2, "bass",
                                    _bass_root(sp) + 12 * octv, vel))
        elif bp == "arp":
            tones = _voicing(span, style.seventh, low=36)
            for k, step in enumerate(range(0, 16, 2)):
                t = step_time(b0, step)
                events.append(Event(t, sixteenth * 1.8, "bass",
                                    tones[k % len(tones)], 0.7))

        # --- chords ---
        cp = style.chord_pattern
        if cp == "pad":
            t = bar_t0
            sp = _chord_at(spans, t)
            for p in _voicing(sp, style.seventh):
                events.append(Event(t, sixteenth * 15.5, "chord", p, 0.45))
        elif cp == "comp":
            for step in (0, 6, 10):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                for p in _voicing(sp, style.seventh):
                    events.append(Event(t, sixteenth * 3.0, "chord", p, 0.5))
        elif cp == "offbeat_stab":
            for step in (2, 6, 10, 14):
                t = step_time(b0, step)
                sp = _chord_at(spans, t)
                for p in _voicing(sp, style.seventh):
                    events.append(Event(t, sixteenth * 1.5, "chord", p, 0.55))
        elif cp == "arp":
            sp = _chord_at(spans, bar_t0)
            tones = _voicing(sp, style.seventh, low=60)
            order = tones + tones[-2:0:-1]
            for k, step in enumerate(range(0, 16, 2)):
                t = step_time(b0, step)
                events.append(Event(t, sixteenth * 2.5, "chord",
                                    order[k % len(order)], 0.5))

    return [e for e in events if e.time < duration]


def events_to_midi(events: list[Event], path: str, tempo_bpm: float) -> None:
    """Write the arrangement as a 3-track (drums/bass/chords) MIDI file."""
    import mido

    GM_DRUM = {"kick": 36, "snare": 38, "hat": 42, "ohat": 46, "ride": 51}
    mid = mido.MidiFile(ticks_per_beat=480)

    def to_ticks(sec: float) -> int:
        return int(round(sec * tempo_bpm / 60.0 * 480))

    groups = {
        "drums": [e for e in events if e.inst in GM_DRUM],
        "bass": [e for e in events if e.inst == "bass"],
        "chords": [e for e in events if e.inst == "chord"],
    }
    programs = {"bass": 33, "chords": 4}  # fingered bass, e-piano
    channels = {"drums": 9, "bass": 1, "chords": 2}

    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("set_tempo",
                                        tempo=mido.bpm2tempo(tempo_bpm)))
    mid.tracks.append(tempo_track)

    for name, evs in groups.items():
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=name))
        ch = channels[name]
        if name in programs:
            track.append(mido.Message("program_change", channel=ch,
                                      program=programs[name]))
        msgs = []
        for e in evs:
            pitch = GM_DRUM.get(e.inst, e.pitch)
            vel = max(1, min(127, int(e.vel * 127)))
            msgs.append((to_ticks(e.time), 1, "note_on", pitch, vel))
            msgs.append((to_ticks(e.time + e.dur), 0, "note_off", pitch, 0))
        msgs.sort(key=lambda m: (m[0], m[1]))
        prev = 0
        for tick, _, kind, pitch, vel in msgs:
            track.append(mido.Message(kind, channel=ch, note=pitch,
                                      velocity=vel, time=tick - prev))
            prev = tick
        mid.tracks.append(track)
    mid.save(path)
