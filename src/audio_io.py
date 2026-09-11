"""Small helpers for reading audio and making fixed-length segments."""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_mono_audio(path, target_sample_rate=22050):
    """Read an audio file, convert it to mono, and resample it if needed."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive")

    samples, original_sample_rate = sf.read(
        str(path), dtype="float32", always_2d=True
    )
    if samples.size == 0:
        raise ValueError("Audio file is empty: " + str(path))

    mono = samples.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains non-finite samples: " + str(path))

    if original_sample_rate != target_sample_rate:
        mono = librosa.resample(
            mono,
            orig_sr=original_sample_rate,
            target_sr=target_sample_rate,
        )

    mono = np.asarray(mono, dtype=np.float32)
    if mono.size == 0:
        raise ValueError("Audio became empty after resampling: " + str(path))
    return mono, target_sample_rate


def split_full_segments(samples, sample_rate, segment_seconds=10.0):
    """Return complete, non-overlapping segments and drop a short tail."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if segment_seconds <= 0:
        raise ValueError("segment_seconds must be positive")

    segment_samples = int(round(sample_rate * segment_seconds))
    if segment_samples <= 0:
        raise ValueError("segment_seconds is too short for this sample rate")

    segment_count = samples.size // segment_samples
    segments = []
    for index in range(segment_count):
        start = index * segment_samples
        end = start + segment_samples
        segments.append(np.asarray(samples[start:end], dtype=np.float32))
    return segments
