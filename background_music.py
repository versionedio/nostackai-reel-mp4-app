"""Quiet background music under a video's narration.

The music is made here from sine tones (four soft chords and light plucks), so it needs no licence and no
file to download. It is as long as the video, fades in and out, and its loudness follows the voice: the
same setting sounds the same in every video. The voice itself is not changed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000

# How far under the voice the music plays, in dB. None: no music. A new level is one entry.
MUSIC_DB_UNDER_VOICE: dict[str, float | None] = {"off": None, "very-light": 28.0, "light": 22.0}
DEFAULT_MUSIC_LEVEL = "very-light"

BAR_SECONDS = 4.0
CHORD_RELEASE_SECONDS = 1.5
FADE_IN_SECONDS = 1.0
FADE_OUT_SECONDS = 2.0
CHORDS = ((45, 57, 60, 64, 67), (41, 57, 60, 65, 69), (48, 55, 60, 64, 71), (43, 55, 59, 62, 69))  # Am7 F Cmaj7 G
PLUCK_ORDER = (1, 3, 4, 2, 3, 4, 1, 3)  # which chord note each half second plays
SILENCE_LEVEL = 0.01  # samples quieter than this are pauses, not voice


def _hz(midi_note: int) -> float:
    return 440 * 2 ** ((midi_note - 69) / 12)


def _chord(notes: tuple[int, ...], sample_count: int) -> np.ndarray:
    t = np.arange(sample_count) / SAMPLE_RATE
    held = BAR_SECONDS + CHORD_RELEASE_SECONDS
    envelope = np.minimum(1, t / 1.2) * np.clip((held - t) / CHORD_RELEASE_SECONDS, 0, 1)
    sound = np.zeros(sample_count)
    for note in notes:
        volume = 0.7 if note < 50 else 0.4
        for ratio, amount in ((1, 0.5), (1.003, 0.35), (2, 0.08)):
            sound += volume * amount * np.sin(2 * np.pi * _hz(note) * ratio * t)
    return sound * envelope


def _pluck(note: int, sample_count: int) -> np.ndarray:
    t = np.arange(sample_count) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * _hz(note + 12) * t) + 0.2 * np.sin(4 * np.pi * _hz(note + 12) * t)
    return 0.35 * np.exp(-4.5 * t) * np.minimum(1, t / 0.008) * tone


def _add_at(track: np.ndarray, start: int, sound: np.ndarray) -> None:
    if start < len(track):
        end = min(len(track), start + len(sound))
        track[start:end] += sound[:end - start]


def make_music(sample_count: int) -> np.ndarray:
    """The music at an average level of 1 (RMS), faded in and out, exactly `sample_count` samples long."""
    music = np.zeros(sample_count)
    bar = int(BAR_SECONDS * SAMPLE_RATE)
    chord_sounds = [_chord(notes, int((BAR_SECONDS + CHORD_RELEASE_SECONDS) * SAMPLE_RATE)) for notes in CHORDS]
    pluck_sounds = {n: _pluck(n, int(1.2 * SAMPLE_RATE)) for notes in CHORDS for n in notes}
    for index, start in enumerate(range(0, sample_count, bar)):
        notes = CHORDS[index % len(CHORDS)]
        _add_at(music, start, chord_sounds[index % len(CHORDS)])
        for step, which in enumerate(PLUCK_ORDER):
            _add_at(music, start + int(step * 0.5 * SAMPLE_RATE), pluck_sounds[notes[which]])
    t = np.arange(sample_count) / SAMPLE_RATE
    music *= np.minimum(1, t / FADE_IN_SECONDS) * np.minimum(1, (sample_count / SAMPLE_RATE - t) / FADE_OUT_SECONDS)
    level = np.sqrt(np.mean(music ** 2)) if sample_count else 0
    return music / level if level else music


def voice_level(audio: np.ndarray) -> float:
    """How loud the voice is (RMS), pauses left out; 0 when nobody speaks."""
    spoken = audio[np.abs(audio) > SILENCE_LEVEL]
    return float(np.sqrt(np.mean(spoken ** 2))) if spoken.size else 0.0


def music_under_voice(voice: np.ndarray, db_under_voice: float) -> np.ndarray | None:
    """The music for this voice track, or None when nobody speaks (there is no level to follow)."""
    level = voice_level(voice)
    if not level:
        return None
    return make_music(len(voice)) * level * 10 ** (-db_under_voice / 20)


def _ffmpeg(args: list[str], step: str, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], input=stdin, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed at step: {step}\n{result.stderr.decode(errors='replace')}")
    return result.stdout


def read_audio(path: Path) -> np.ndarray:
    raw = _ffmpeg(["-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"], "read the narration")
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def add_background_music(video: Path, level_name: str) -> bool:
    """Mixes the music under `video`'s narration, in place; the picture is copied as it is. False when the
    level is "off" or the video has no voice, and the file is then untouched."""
    db_under_voice = MUSIC_DB_UNDER_VOICE[level_name]
    if db_under_voice is None:
        return False
    music = music_under_voice(read_audio(video), db_under_voice)
    if music is None:
        return False
    mixed = video.with_name(f"{video.stem}.with-music{video.suffix}")
    try:
        _ffmpeg(["-i", str(video), "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "-",
                 "-filter_complex",
                 "[0:a][1:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=0[mixed]",
                 "-map", "0:v", "-map", "[mixed]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(mixed)],
                "add the background music", music.astype(np.float32).tobytes())
        mixed.replace(video)
    finally:
        mixed.unlink(missing_ok=True)
    return True
