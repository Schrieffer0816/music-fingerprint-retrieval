"""Shared helpers for full-recording rolling-DTW threshold experiments."""

import csv
import hashlib
import threading
from pathlib import Path

import numpy as np
import psutil


ROOT = Path(__file__).resolve().parents[3]
REFERENCE_INDEX = ROOT / "data/features/musicnet_reference_full_cqt_hop1024_v1/musicnet_reference_full_features_v1.csv"
REFERENCE_ROOT = REFERENCE_INDEX.parent


class PeakMemory:
    """Sample total RSS of this process and its live worker processes."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            processes = [self.process] + self.process.children(recursive=True)
            total = 0
            for process in processes:
                try:
                    total += process.memory_info().rss
                except psutil.Error:
                    pass
            self.peak_bytes = max(self.peak_bytes, total)
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def read_csv(path):
    """Read a CSV file and return its rows as dictionaries."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    """Write CSV rows atomically, creating the parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path):
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_reference(row):
    """Load cached full-recording Chroma after checking its settings."""
    path = REFERENCE_ROOT / row["feature_relpath"]
    with np.load(path, allow_pickle=False) as feature:
        if int(feature["sample_rate"]) != 22050 or int(feature["hop_length"]) != 1024:
            raise ValueError("Wrong reference settings: " + str(path))
        return feature["chroma"]


def query_chroma(row):
    """Extract hop-1024 Chroma from a manifest query after verifying its hash."""
    from src.audio_io import load_mono_audio
    from src.features import extract_cqt_and_chroma

    path = ROOT / row["query_audio_relpath"]
    if sha256(path) != row["query_audio_sha256"]:
        raise ValueError("Query audio hash changed: " + row["query_id"])
    samples, sample_rate = load_mono_audio(path, target_sample_rate=22050)
    _, chroma = extract_cqt_and_chroma(samples, sample_rate, hop_length=1024)
    return chroma
