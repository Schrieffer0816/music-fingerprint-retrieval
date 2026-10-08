"""Add one Canon piano recording to the cached 304-track full-recording library.

The original MusicNet manifest, feature index, and feature files are not changed.
The new index stays beside the existing features so all 304 files can be reused.
"""

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.preprocessing.extract_full_recording_features import (  # noqa: E402
    FIELDS as FEATURE_FIELDS, HOP_LENGTH, SAMPLE_RATE, extract_one,
    inspect_feature, make_index_row, read_csv, write_index,
)


SOURCE_MANIFEST = ROOT / "data/manifests/musicnet_reference_full_v1.csv"
CANON_MANIFEST = ROOT / "data/manifests/musicnet_small_frozen_canon_v1.csv"
OUTPUT_MANIFEST = ROOT / "data/manifests/musicnet_canon_demo_full_v1.csv"
FEATURE_ROOT = ROOT / "data/features/musicnet_reference_full_cqt_hop1024_v1"
SOURCE_INDEX = FEATURE_ROOT / "musicnet_reference_full_features_v1.csv"
OUTPUT_INDEX = FEATURE_ROOT / "musicnet_canon_demo_full_features_v1.csv"
AUDIO_ROOT = ROOT / "data/raw"
CANON_ID = "canon_piano_lee_galloway"
CANON_FEATURE = Path("tracks/canon_piano_lee_galloway.npz")


def write_manifest(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def output_is_current(path, fields, rows):
    """Return true when an existing output matches the rows we would write."""
    if path.exists():
        if read_csv(path) != [{key: str(row[key]) for key in fields} for row in rows]:
            raise ValueError("Existing output differs; choose a new version: " + str(path))
        return True
    return False


def main():
    musicnet_rows = read_csv(SOURCE_MANIFEST)
    feature_rows = read_csv(SOURCE_INDEX)
    if len(musicnet_rows) != 304 or len(feature_rows) != 304:
        raise ValueError("Expected the existing 304-track MusicNet library")
    if len({row["work_id"] for row in musicnet_rows}) != 304:
        raise ValueError("MusicNet reference works are not unique")
    features_by_id = {row["musicnet_id"]: row for row in feature_rows}
    if len(features_by_id) != 304:
        raise ValueError("MusicNet feature IDs are not unique")

    demo_manifest = []
    demo_index = []
    for source in musicnet_rows:
        feature = features_by_id.get(source["musicnet_id"])
        if feature is None or feature["work_id"] != source["work_id"]:
            raise ValueError("MusicNet manifest and feature index differ")
        if int(feature["sample_rate"]) != SAMPLE_RATE or int(feature["hop_length"]) != HOP_LENGTH:
            raise ValueError("Existing feature settings differ from the demo settings")
        if not (FEATURE_ROOT / feature["feature_relpath"]).is_file():
            raise FileNotFoundError("Missing MusicNet feature: " + feature["feature_relpath"])
        if not (AUDIO_ROOT / "musicnet" / source["audio_relpath"]).is_file():
            raise FileNotFoundError("Missing MusicNet audio: " + source["audio_relpath"])
        manifest_row = dict(source)
        manifest_row["audio_relpath"] = "musicnet/" + source["audio_relpath"]
        index_row = dict(feature)
        index_row["audio_relpath"] = manifest_row["audio_relpath"]
        demo_manifest.append(manifest_row)
        demo_index.append(index_row)

    canon_rows = [row for row in read_csv(CANON_MANIFEST) if row["track_id"] == CANON_ID]
    if len(canon_rows) != 1 or canon_rows[0]["split"] != "reference":
        raise ValueError("Expected one Canon piano reference in the extension manifest")
    canon = canon_rows[0]
    canon_audio = AUDIO_ROOT / canon["audio_relpath"]
    if not canon_audio.is_file():
        raise FileNotFoundError(canon_audio)
    if canon["work_id"] in {row["work_id"] for row in musicnet_rows}:
        raise ValueError("Canon work ID already exists in the MusicNet library")

    canon_manifest = {field: "" for field in musicnet_rows[0]}
    canon_manifest.update({
        "work_id": canon["work_id"], "track_id": canon["track_id"],
        "musicnet_id": CANON_ID, "split": "reference",
        "composer": canon["composer"], "composition": canon["composition"],
        "catalog_name": canon["catalog_name"], "movement": canon["movement"],
        "ensemble": canon["ensemble"], "source": canon["source"],
        "transcriber": canon["transcriber"],
        "audio_seconds": canon["audio_seconds"],
        "sample_rate": canon["sample_rate"], "channels": canon["channels"],
        "audio_relpath": canon["audio_relpath"],
        "license_status": canon["license_status"],
    })
    feature_path = FEATURE_ROOT / CANON_FEATURE
    if feature_path.exists():
        num_samples, frames, source_stat = inspect_feature(feature_path, canon_audio)
        print("Reused Canon feature:", feature_path)
    else:
        num_samples, frames, source_stat = extract_one(canon_audio, feature_path)
        print("Created Canon feature:", feature_path)
    canon_index = make_index_row(
        canon_manifest, CANON_FEATURE, num_samples, frames, source_stat
    )
    demo_manifest.append(canon_manifest)
    demo_index.append(canon_index)

    manifest_fields = list(musicnet_rows[0])
    if output_is_current(OUTPUT_MANIFEST, manifest_fields, demo_manifest):
        print("Reused:", OUTPUT_MANIFEST)
    else:
        write_manifest(OUTPUT_MANIFEST, manifest_fields, demo_manifest)
        print("Created:", OUTPUT_MANIFEST)
    if output_is_current(OUTPUT_INDEX, FEATURE_FIELDS, demo_index):
        print("Reused:", OUTPUT_INDEX)
    else:
        write_index(OUTPUT_INDEX, demo_index)
        print("Created:", OUTPUT_INDEX)
    print("Demo references:", len(demo_index))
    print("Audio root:", AUDIO_ROOT)


if __name__ == "__main__":
    main()
