"""Validate and summarize the full hop-1024 rolling-DTW validation run."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
QUERY_MANIFEST = ROOT / "data/manifests/threshold_validation_provisional_v1.csv"
REFERENCE_INDEX = ROOT / "data/features/musicnet_reference_full_cqt_hop1024_v1/musicnet_reference_full_features_v1.csv"
OUTPUT = ROOT / "results/runs/threshold_validation_rolling_hop1024_v1"
SUMMARY = OUTPUT / "summary.csv"
OLD_RUN = ROOT / "results/runs/wrong_top1_rolling_hop1024_v1/summary.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    queries = read_csv(QUERY_MANIFEST)
    references = read_csv(REFERENCE_INDEX)
    summary = read_csv(SUMMARY)
    query_by_id = {row["query_id"]: row for row in queries}
    expected_refs = {row["musicnet_id"] for row in references}
    if len(queries) != 100 or len(references) != 304 or len(summary) != 100:
        raise ValueError("Run must contain all 100 queries and 304 references")
    if {row["query_id"] for row in summary} != set(query_by_id):
        raise ValueError("Summary query IDs do not match the validation manifest")

    for result in summary:
        qid = result["query_id"]
        pairs = read_csv(OUTPUT / (qid + "_pairs.csv"))
        if len(pairs) != 304 or {row["musicnet_id"] for row in pairs} != expected_refs:
            raise ValueError("Incomplete reference coverage: " + qid)
        ranked = sorted(pairs, key=lambda row: (float(row["score"]), row["musicnet_id"]))
        if ranked[0]["reference_work_id"] != result["top1_work_id"]:
            raise ValueError("Top-1 mismatch: " + qid)
        source = query_by_id[qid]
        if any(result[field] != source[field] for field in (
            "label", "source_dataset", "instrument", "target_work_id"
        )):
            raise ValueError("Label or target mismatch: " + qid)

    positives = [row for row in summary if row["label"] == "in_library"]
    negatives = [row for row in summary if row["label"] == "out_of_library"]
    if len(positives) != 40 or len(negatives) != 60:
        raise ValueError("Expected 40 positives and 60 negatives")
    p_scores = [float(row["top1_score"]) for row in positives]
    n_scores = [float(row["top1_score"]) for row in negatives]
    auc = sum(1 if p < n else 0.5 if p == n else 0
              for p in p_scores for n in n_scores) / (len(p_scores) * len(n_scores))

    thresholds = sorted(set(p_scores + n_scores))
    roc = [{"threshold": "below_minimum", "tpr": 0.0, "fpr": 0.0}]
    for threshold in thresholds:
        tpr = sum(score <= threshold for score in p_scores) / len(p_scores)
        fpr = sum(score <= threshold for score in n_scores) / len(n_scores)
        roc.append({"threshold": threshold, "tpr": tpr, "fpr": fpr})
    best = max(roc[1:], key=lambda row: (row["tpr"] - row["fpr"], row["tpr"], -row["fpr"]))

    by_instrument = {}
    for instrument in sorted({row["instrument"] for row in positives}):
        rows = [row for row in positives if row["instrument"] == instrument]
        by_instrument[instrument] = {
            "positive_count": len(rows),
            "top1_correct": sum(int(row["top1_correct"]) for row in rows),
            "recall_at_5": sum(int(row["target_rank"]) <= 5 for row in rows) / len(rows),
        }
    metrics = {
        "query_count": len(summary), "reference_count": len(references),
        "positive_count": len(positives), "negative_count": len(negatives),
        "top1_correct": sum(int(row["top1_correct"]) for row in positives),
        "recall_at_5": sum(int(row["target_rank"]) <= 5 for row in positives) / len(positives),
        "auc_top1_min_distance": auc,
        "score_threshold_direction": "accept as in-library when top1_score <= threshold",
        "youden_threshold_candidate": best["threshold"],
        "youden_tpr": best["tpr"], "youden_fpr": best["fpr"],
        "youden_specificity": 1.0 - best["fpr"],
        "mean_query_wall_seconds": sum(float(row["total_seconds"]) for row in summary) / len(summary),
        "max_sampled_peak_rss_mb": max(float(row["peak_rss_mb"]) for row in summary),
        "positive_by_instrument": by_instrument,
        "threshold_note": "Validation-derived candidate only; evaluate once on the independent test set after locking.",
    }
    write_csv(OUTPUT / "roc_points.csv", ["threshold", "tpr", "fpr"], roc)
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    if OLD_RUN.is_file():
        old = {row["query_id"]: row for row in read_csv(OLD_RUN)}
        if len(old) != 23:
            raise ValueError("Expected 23-query zero-shift diagnostic run")
        mismatches = []
        for qid, previous in old.items():
            current = next(row for row in summary if row["query_id"] == qid)
            if (previous["target_rank"] != current["target_rank"]
                    or previous["new_top1_work_id"] != current["top1_work_id"]):
                mismatches.append(qid)
        if mismatches:
            raise ValueError("Overlap differs from the 23-query run: " + ", ".join(mismatches))

    print(json.dumps(metrics, indent=2))
    if OLD_RUN.is_file():
        print("23-query overlap: identical target ranks and Top-1 works")
    print("Outputs:", OUTPUT / "metrics.json", OUTPUT / "roc_points.csv")


if __name__ == "__main__":
    main()
