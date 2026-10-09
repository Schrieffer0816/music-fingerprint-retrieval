"""Search full MusicNet recordings with the validated Delta Chroma method."""

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_io import load_mono_audio
from src.chroma_delta import chroma_delta
from src.dtw import frame_cosine_distance
from src.features import extract_cqt_and_chroma
from src.subsequence_dtw import align_cost_matrix, score_chroma_rolling


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = ROOT / "data/features/musicnet_reference_full_cqt_hop1024_v1/musicnet_reference_full_features_v1.csv"
DEFAULT_AUDIO_ROOT = ROOT / "data/raw/musicnet"
DEFAULT_MANIFEST = ROOT / "data/manifests/musicnet_reference_full_v1.csv"
SAMPLE_RATE = 22050
HOP_LENGTH = 1024
DELTA_HALF_WINDOW = 5
MIN_QUERY_SECONDS = 5


@dataclass
class Match:
    musicnet_id: str
    composer: str
    composition: str
    movement: str
    score: float
    start_seconds: float
    end_seconds: float
    query_seconds: float
    reference_audio_path: Path


def load_reference_index(
    index_path=DEFAULT_INDEX,
    audio_root=DEFAULT_AUDIO_ROOT,
    manifest_path=DEFAULT_MANIFEST,
):
    """Read the local full-recording feature index and check its paths."""
    index_path = Path(index_path).resolve()
    audio_root = Path(audio_root).resolve()
    manifest_path = Path(manifest_path).resolve()
    if not index_path.is_file():
        raise FileNotFoundError("Reference feature index is missing: " + str(index_path))
    if not audio_root.is_dir():
        raise FileNotFoundError("MusicNet audio directory is missing: " + str(audio_root))
    if not manifest_path.is_file():
        raise FileNotFoundError("MusicNet reference manifest is missing: " + str(manifest_path))

    with index_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    with manifest_path.open(encoding="utf-8-sig", newline="") as file:
        metadata = {row["musicnet_id"]: row for row in csv.DictReader(file)}
    if not rows:
        raise ValueError("The reference feature index is empty")
    if len({row["musicnet_id"] for row in rows}) != len(rows):
        raise ValueError("Reference MusicNet IDs must be unique")
    if len({row["work_id"] for row in rows}) != len(rows):
        raise ValueError("The demo requires one reference recording per work")

    feature_root = index_path.parent
    for row in rows:
        source = metadata.get(row["musicnet_id"])
        if source is None or source["work_id"] != row["work_id"]:
            raise ValueError("Reference metadata does not match the feature index")
        for field in ("composer", "composition", "movement"):
            row[field] = source[field]
        if int(row["sample_rate"]) != SAMPLE_RATE or int(row["hop_length"]) != HOP_LENGTH:
            raise ValueError("Reference features must use 22050 Hz and hop 1024")
        feature_path = (feature_root / row["feature_relpath"]).resolve()
        audio_path = (audio_root / row["audio_relpath"]).resolve()
        if not feature_path.is_relative_to(feature_root) or not audio_path.is_relative_to(audio_root):
            raise ValueError("Reference path escapes its data directory")
        if not feature_path.is_file():
            raise FileNotFoundError("Reference feature is missing: " + str(feature_path))
        row["feature_path"] = feature_path
        row["audio_path"] = audio_path
    return rows


def load_reference_chroma(row):
    with np.load(row["feature_path"], allow_pickle=False) as feature:
        if int(feature["sample_rate"]) != SAMPLE_RATE or int(feature["hop_length"]) != HOP_LENGTH:
            raise ValueError("Reference feature settings changed: " + str(row["feature_path"]))
        return feature["chroma"]


def score_reference(task):
    """Score one reference; this top-level function can run in a worker process."""
    query_delta, row = task
    if int(row["frames"]) < (query_delta.shape[1] + 2) // 2:
        return float("inf"), -1, row
    reference_delta = chroma_delta(load_reference_chroma(row), DELTA_HALF_WINDOW)
    score, end_frame = score_chroma_rolling(query_delta, reference_delta, distance_scale=0.5)
    return score, end_frame, row


def search_audio_top_k(query_path, reference_rows, workers=4, top_k=5):
    """Return the closest recordings and their approximate matched intervals."""
    samples, sample_rate = load_mono_audio(query_path, target_sample_rate=SAMPLE_RATE)
    return search_samples_top_k(samples, sample_rate, reference_rows, workers, top_k)


def search_samples_top_k(samples, sample_rate, reference_rows, workers=4, top_k=5, pool=None):
    """Search samples already loaded as mono audio, without reading the file again."""
    matches = None
    for _, _, result in iter_search_samples_top_k(
        samples, sample_rate, reference_rows, workers, top_k, pool
    ):
        if result is not None:
            matches = result
    return matches


def _score_references(query_delta, reference_rows, workers, pool):
    tasks = ((query_delta, row) for row in reference_rows)
    if workers == 1:
        yield from map(score_reference, tasks)
    elif pool is None:
        with ProcessPoolExecutor(max_workers=workers) as new_pool:
            yield from _score_references(query_delta, reference_rows, workers, new_pool)
    else:
        futures = [pool.submit(score_reference, task) for task in tasks]
        for future in as_completed(futures):
            yield future.result()


def iter_search_samples_top_k(samples, sample_rate, reference_rows, workers=4, top_k=5, pool=None):
    """Yield completed reference counts, then the final Top-K matches."""
    if not reference_rows:
        raise ValueError("No reference recordings are available")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if not 1 <= top_k <= len(reference_rows):
        raise ValueError("top_k must be between 1 and the reference count")

    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Query samples must use {SAMPLE_RATE} Hz")
    duration = len(samples) / sample_rate
    if duration < MIN_QUERY_SECONDS:
        raise ValueError("Please upload at least 5 seconds of audio")
    _, query_chroma = extract_cqt_and_chroma(samples, sample_rate, hop_length=HOP_LENGTH)
    query_delta = chroma_delta(query_chroma, DELTA_HALF_WINDOW)
    scored = []
    total = len(reference_rows)
    for completed, item in enumerate(_score_references(query_delta, reference_rows, workers, pool), 1):
        scored.append(item)
        yield completed, total, None
    ranked = sorted(
        (item for item in scored if np.isfinite(item[0])),
        key=lambda item: (item[0], item[2]["musicnet_id"]),
    )[:top_k]
    if not ranked:
        raise ValueError("The query is too long to align with any reference recording")
    matches = []
    for score, end_frame, row in ranked:
        reference_delta = chroma_delta(load_reference_chroma(row), DELTA_HALF_WINDOW)
        cost = frame_cosine_distance(query_delta, reference_delta) / 2.0
        alignment = align_cost_matrix(cost, subsequence=True, step_cost="covered_frames")
        if abs(alignment["score"] - score) > 1e-4 or int(alignment["path"][-1, 1]) != end_frame:
            raise RuntimeError("Rolling score and recovered path do not agree")
        start_frame = int(alignment["path"][0, 1])
        matches.append(Match(
            musicnet_id=row["musicnet_id"],
            composer=row["composer"],
            composition=row["composition"],
            movement=row["movement"],
            score=score,
            start_seconds=start_frame * HOP_LENGTH / SAMPLE_RATE,
            end_seconds=(end_frame + 1) * HOP_LENGTH / SAMPLE_RATE,
            query_seconds=duration,
            reference_audio_path=row["audio_path"],
        ))
    yield total, total, matches


def search_audio(query_path, reference_rows, workers=4):
    """Keep the original single-result interface for existing callers."""
    return search_audio_top_k(query_path, reference_rows, workers=workers, top_k=1)[0]


def read_matched_audio(match):
    """Read only the matched interval from the original reference WAV."""
    with sf.SoundFile(match.reference_audio_path) as audio:
        start = max(0, round(match.start_seconds * audio.samplerate))
        end = min(audio.frames, round(match.end_seconds * audio.samplerate))
        if end <= start:
            raise ValueError("The matched reference interval is empty")
        audio.seek(start)
        excerpt = audio.read(end - start, dtype="float32", always_2d=True)
        if excerpt.shape[1] == 1:
            excerpt = excerpt[:, 0]
        return audio.samplerate, excerpt
