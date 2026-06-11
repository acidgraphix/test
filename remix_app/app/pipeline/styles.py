"""Prompt -> arrangement style parameters.

The free-text prompt (Japanese or English) is scanned for genre / mood /
tempo keywords and mapped onto concrete arrangement parameters used by the
arranger and synthesizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Style:
    name: str = "pop"
    tempo_scale: float = 1.0        # multiply the detected tempo
    swing: float = 0.0              # 0 = straight, 0.6 = strong shuffle
    drum_pattern: str = "four_on_floor"
    bass_pattern: str = "roots"     # roots | octave | walking | offbeat | arp
    chord_pattern: str = "pad"      # pad | comp | offbeat_stab | arp
    chord_wave: str = "saw"         # saw | square | triangle | epiano
    bass_wave: str = "triangle"
    brightness: float = 0.6         # lowpass amount for pads, 0..1
    drum_energy: float = 0.8        # velocity scaling
    seventh: bool = False           # extend triads to 7th chords


_PRESETS: dict[str, Style] = {
    "lofi": Style(name="lo-fi hip hop", tempo_scale=0.85, swing=0.55,
                  drum_pattern="boom_bap", bass_pattern="roots",
                  chord_pattern="pad", chord_wave="epiano",
                  bass_wave="triangle", brightness=0.35, drum_energy=0.55,
                  seventh=True),
    "jazz": Style(name="jazz", tempo_scale=1.0, swing=0.62,
                  drum_pattern="jazz_ride", bass_pattern="walking",
                  chord_pattern="comp", chord_wave="epiano",
                  bass_wave="triangle", brightness=0.5, drum_energy=0.5,
                  seventh=True),
    "bossa": Style(name="bossa nova", tempo_scale=0.95, swing=0.0,
                   drum_pattern="bossa", bass_pattern="octave",
                   chord_pattern="comp", chord_wave="epiano",
                   bass_wave="triangle", brightness=0.5, drum_energy=0.45,
                   seventh=True),
    "edm": Style(name="EDM / house", tempo_scale=1.1, swing=0.0,
                 drum_pattern="four_on_floor", bass_pattern="offbeat",
                 chord_pattern="offbeat_stab", chord_wave="saw",
                 bass_wave="saw", brightness=0.85, drum_energy=1.0),
    "rock": Style(name="rock", tempo_scale=1.05, swing=0.0,
                  drum_pattern="rock", bass_pattern="eighth_roots",
                  chord_pattern="comp", chord_wave="saw",
                  bass_wave="square", brightness=0.7, drum_energy=1.0),
    "reggae": Style(name="reggae", tempo_scale=0.9, swing=0.15,
                    drum_pattern="one_drop", bass_pattern="roots",
                    chord_pattern="offbeat_stab", chord_wave="epiano",
                    bass_wave="triangle", brightness=0.45, drum_energy=0.6),
    "funk": Style(name="funk", tempo_scale=1.0, swing=0.3,
                  drum_pattern="funk", bass_pattern="funk",
                  chord_pattern="offbeat_stab", chord_wave="epiano",
                  bass_wave="square", brightness=0.7, drum_energy=0.9,
                  seventh=True),
    "ballad": Style(name="ballad", tempo_scale=0.8, swing=0.0,
                    drum_pattern="ballad", bass_pattern="roots",
                    chord_pattern="arp", chord_wave="epiano",
                    bass_wave="triangle", brightness=0.4, drum_energy=0.4),
    "techno": Style(name="techno", tempo_scale=1.15, swing=0.0,
                    drum_pattern="four_on_floor", bass_pattern="arp",
                    chord_pattern="offbeat_stab", chord_wave="saw",
                    bass_wave="saw", brightness=0.9, drum_energy=1.0),
    "pop": Style(name="pop", tempo_scale=1.0, swing=0.0,
                 drum_pattern="pop", bass_pattern="eighth_roots",
                 chord_pattern="pad", chord_wave="saw",
                 bass_wave="triangle", brightness=0.65, drum_energy=0.8),
}

# keyword (lowercased substring) -> preset key
_GENRE_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("lofi", "lo-fi", "ローファイ", "チル", "chill"), "lofi"),
    (("bossa", "ボサノバ", "ボサ"), "bossa"),
    (("jazz", "ジャズ", "スウィング", "swing"), "jazz"),
    (("edm", "house", "ハウス", "ダンス", "dance", "クラブ"), "edm"),
    (("techno", "テクノ", "トランス", "trance"), "techno"),
    (("rock", "ロック", "パンク", "punk", "バンド"), "rock"),
    (("reggae", "レゲエ", "ska", "スカ"), "reggae"),
    (("funk", "ファンク", "ディスコ", "disco"), "funk"),
    (("ballad", "バラード", "しっとり", "切ない", "アコースティック",
      "acoustic"), "ballad"),
    (("pop", "ポップ", "アイドル"), "pop"),
]

_TEMPO_KEYWORDS: list[tuple[tuple[str, ...], float]] = [
    (("速く", "速い", "アップテンポ", "fast", "faster", "uptempo", "疾走"), 1.2),
    (("遅く", "遅い", "スロー", "slow", "ゆったり", "まったり"), 0.8),
]


def parse_prompt(prompt: str) -> Style:
    p = (prompt or "").lower()
    style = _PRESETS["pop"]
    for keywords, preset in _GENRE_KEYWORDS:
        if any(k in p for k in keywords):
            style = _PRESETS[preset]
            break
    # copy so tempo tweaks don't mutate the preset
    style = Style(**vars(style))
    for keywords, scale in _TEMPO_KEYWORDS:
        if any(k in p for k in keywords):
            style.tempo_scale *= scale
            break
    if any(k in p for k in ("激し", "intense", "energetic", "盛り上")):
        style.drum_energy = min(1.0, style.drum_energy + 0.2)
        style.brightness = min(1.0, style.brightness + 0.15)
    if any(k in p for k in ("静か", "おだやか", "穏やか", "soft", "quiet", "gentle")):
        style.drum_energy = max(0.3, style.drum_energy - 0.25)
        style.brightness = max(0.2, style.brightness - 0.2)
    return style
