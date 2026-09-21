"""CQT, STFT, and Chroma feature extraction helpers."""

import librosa
import numpy as np


DEFAULT_HOP_LENGTH = 512
DEFAULT_FMIN_HZ = float(librosa.note_to_hz("A0"))
DEFAULT_N_BINS = 96
DEFAULT_BINS_PER_OCTAVE = 12
DEFAULT_N_CHROMA = 12
DEFAULT_STFT_N_FFT = 4096
DEFAULT_STFT_WIN_LENGTH = 4096
DEFAULT_STFT_WINDOW = "hann"

FEATURE_STORAGE_KEYS = {
    "cqt": "cqt_db",
    "chroma": "chroma",
}


def feature_storage_key(feature_name):
    """Return the array name used inside one cached feature file."""
    try:
        return FEATURE_STORAGE_KEYS[feature_name]
    except KeyError:
        raise ValueError("feature_name must be cqt or chroma")


def extract_cqt_and_chroma(
    samples,
    sample_rate,
    hop_length=DEFAULT_HOP_LENGTH,
    fmin_hz=DEFAULT_FMIN_HZ,
    n_bins=DEFAULT_N_BINS,
    bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
    n_chroma=DEFAULT_N_CHROMA,
):
    """Extract a log-magnitude CQT and a Chroma-CQT matrix."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if hop_length <= 0:
        raise ValueError("hop_length must be positive")
    if fmin_hz <= 0:
        raise ValueError("fmin_hz must be positive")
    if n_bins <= 0 or bins_per_octave <= 0:
        raise ValueError("n_bins and bins_per_octave must be positive")
    if n_bins % bins_per_octave != 0:
        raise ValueError("n_bins must be a whole number of octaves")
    if n_chroma <= 0:
        raise ValueError("n_chroma must be positive")

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("samples must be a non-empty one-dimensional array")
    if not np.isfinite(samples).all():
        raise ValueError("samples contain non-finite values")

    cqt_complex = librosa.cqt(
        samples,
        sr=sample_rate,
        hop_length=hop_length,
        fmin=fmin_hz,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        dtype=np.complex64,
    )
    cqt_magnitude = np.abs(cqt_complex)
    cqt_db = librosa.amplitude_to_db(cqt_magnitude, ref=np.max, top_db=80.0)

    chroma = librosa.feature.chroma_cqt(
        C=cqt_magnitude,
        sr=sample_rate,
        hop_length=hop_length,
        fmin=fmin_hz,
        n_chroma=n_chroma,
        n_octaves=n_bins // bins_per_octave,
        bins_per_octave=bins_per_octave,
        norm=2,
    )

    cqt_db = np.asarray(cqt_db, dtype=np.float32)
    chroma = np.asarray(chroma, dtype=np.float32)
    if not np.isfinite(cqt_db).all() or not np.isfinite(chroma).all():
        raise ValueError("feature extraction produced non-finite values")
    if cqt_db.shape[1] != chroma.shape[1]:
        raise ValueError("CQT and Chroma have different frame counts")
    return cqt_db, chroma


def extract_stft_and_chroma(
    samples,
    sample_rate,
    hop_length=DEFAULT_HOP_LENGTH,
    n_fft=DEFAULT_STFT_N_FFT,
    win_length=DEFAULT_STFT_WIN_LENGTH,
    window=DEFAULT_STFT_WINDOW,
    n_chroma=DEFAULT_N_CHROMA,
):
    """Extract a log-magnitude STFT and a Chroma-STFT matrix."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if hop_length <= 0:
        raise ValueError("hop_length must be positive")
    if n_fft <= 0:
        raise ValueError("n_fft must be positive")
    if win_length <= 0 or win_length > n_fft:
        raise ValueError("win_length must be positive and no larger than n_fft")
    if n_chroma <= 0:
        raise ValueError("n_chroma must be positive")

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("samples must be a non-empty one-dimensional array")
    if not np.isfinite(samples).all():
        raise ValueError("samples contain non-finite values")

    stft_complex = librosa.stft(
        samples,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
    )
    stft_magnitude = np.abs(stft_complex)
    stft_db = librosa.amplitude_to_db(
        stft_magnitude,
        ref=np.max,
        top_db=80.0,
    )
    chroma = librosa.feature.chroma_stft(
        S=stft_magnitude,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        tuning=0.0,
        n_chroma=n_chroma,
        norm=2,
    )

    stft_db = np.asarray(stft_db, dtype=np.float32)
    chroma = np.asarray(chroma, dtype=np.float32)
    if not np.isfinite(stft_db).all() or not np.isfinite(chroma).all():
        raise ValueError("feature extraction produced non-finite values")
    if stft_db.shape[1] != chroma.shape[1]:
        raise ValueError("STFT and Chroma have different frame counts")
    return stft_db, chroma
