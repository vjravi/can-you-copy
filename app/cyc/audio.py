"""Decoding uploads with ffmpeg and reading waveforms."""

import subprocess
import sys
import wave
from array import array
from pathlib import Path

MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 60
# Plain audio containers only: playlists could make ffmpeg read other files.
_FORMATS = "wav,w64,mp3,ogg,flac,mov,matroska,webm,aac,aiff,caf,amr"


class AudioError(ValueError):
    pass


def _ffmpeg(source: Path, target: Path, extra: list[str]) -> None:
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-protocol_whitelist", "file,pipe",
        "-format_whitelist", _FORMATS,
        "-i", str(source),
        "-map", "0:a:0", "-ac", "1", *extra,
        "-t", str(MAX_SECONDS + 1),
        "-c:a", "pcm_s16le", "-f", "wav", str(target),
    ]  # fmt: skip
    try:
        subprocess.run(command, capture_output=True, timeout=60, check=True)
    except subprocess.TimeoutExpired:
        raise AudioError("Decoding took too long. Try a shorter or simpler file.") from None
    except subprocess.CalledProcessError:
        raise AudioError("This file could not be read as audio.") from None


def info(path: Path) -> tuple[float, int]:
    """Duration in seconds and sample rate of a PCM WAV file."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


def decode(source: Path, target: Path, target_16k: Path) -> tuple[float, int]:
    """Write mono WAVs at the original rate and at 16 kHz; return duration and rate."""
    _ffmpeg(source, target, [])
    duration, rate = info(target)
    if duration > MAX_SECONDS:
        raise AudioError(f"Clips can be at most {MAX_SECONDS} seconds long.")
    if duration < 0.1:
        raise AudioError("This recording is empty or too short.")
    _ffmpeg(target, target_16k, ["-ar", "16000"])
    return round(duration, 3), rate


def peaks(path: Path, n: int) -> dict:
    """Waveform envelope, scaled so the loudest point is 1."""
    with wave.open(str(path), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        if w.getsampwidth() != 2:
            raise AudioError("The waveform is not available for this file.")
        samples = array("h", w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        samples.byteswap()
    frames = len(samples) // channels
    n = max(1, min(n, frames))
    values = []
    for i in range(n):
        chunk = samples[i * frames // n * channels : (i + 1) * frames // n * channels]
        values.append(max(max(chunk, default=0), -min(chunk, default=0)))
    top = max(values, default=0) or 1
    return {"duration_s": round(frames / rate, 3), "peaks": [round(v / top, 3) for v in values]}


def resample_16k(source: Path, target: Path) -> None:
    _ffmpeg(source, target, ["-ar", "16000"])
