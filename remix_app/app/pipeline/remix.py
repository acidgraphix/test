"""End-to-end remix pipeline.

  audio file -> MIDI transcription -> chord progression
             -> prompt-styled backing track -> remix mix-down
"""
from __future__ import annotations

import json
import os

import librosa
import numpy as np
import soundfile as sf

from . import arrange, chords, styles, synth, transcribe

SR = synth.SR


def run(audio_path: str, prompt: str, out_dir: str,
        progress=lambda stage: None) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    progress("音源を読み込み中...")
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    duration = len(y) / SR

    progress("MIDIに変換中（音高検出）...")
    notes, method = transcribe.transcribe(audio_path)

    progress("コード進行を解析中...")
    analysis = chords.analyze(audio_path, sr=SR)
    spans = analysis["spans"]
    tempo = analysis["tempo"]

    transcribe.notes_to_midi(notes, os.path.join(out_dir, "transcription.mid"),
                             tempo_bpm=tempo)

    progress("プロンプトからスタイルを決定中...")
    style = styles.parse_prompt(prompt)

    rate = style.tempo_scale
    if abs(rate - 1.0) > 0.01:
        progress(f"テンポを {rate:.2f}x に変更中...")
        y = librosa.effects.time_stretch(y, rate=rate)
        duration = len(y) / SR
        beats = [b / rate for b in analysis["beats"]]
        for s in spans:
            s.start /= rate
            s.end /= rate
    else:
        beats = analysis["beats"]

    progress(f"{style.name} のオケを生成中...")
    events = arrange.arrange(spans, beats, duration, style)
    arrange.events_to_midi(events, os.path.join(out_dir, "backing.mid"),
                           tempo_bpm=tempo * rate)

    progress("オケをレンダリング中...")
    backing = synth.render(events, duration, style)

    progress("ミックスダウン中...")
    n = min(len(y), len(backing))
    orig = y[:n] / (np.max(np.abs(y)) or 1.0)
    remix = orig * 0.55 + backing[:n] * 0.9
    peak = np.max(np.abs(remix)) or 1.0
    remix = remix / peak * 0.95

    sf.write(os.path.join(out_dir, "backing.wav"), backing, SR)
    sf.write(os.path.join(out_dir, "remix.wav"), remix, SR)

    result = {
        "tempo": round(tempo, 1),
        "remix_tempo": round(tempo * rate, 1),
        "key": analysis["key"],
        "duration": round(duration, 1),
        "style": style.name,
        "transcription_method": method,
        "n_notes": len(notes),
        "progression": [
            {"label": s.label, "start": round(s.start, 2), "end": round(s.end, 2)}
            for s in spans
        ],
        "files": {
            "transcription_midi": "transcription.mid",
            "backing_midi": "backing.mid",
            "backing_wav": "backing.wav",
            "remix_wav": "remix.wav",
        },
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result
