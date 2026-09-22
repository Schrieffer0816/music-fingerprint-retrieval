#!/usr/bin/env bash
# Run the selected retrieval configuration from the project root.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash configs/retrieval_v1.sh QUERY_AUDIO [OUTPUT_CSV]' >&2
  exit 2
fi
NUMBA_NUM_THREADS=8 ./.venv/Scripts/python.exe scripts/retrieval/run_work_level_retrieval_from_audio.py \
  --query-audio "$1" \
  --feature-index data/features/musicnet_e14_medium_cqt_hop512_v1/musicnet_e14_medium_cqt_hop512_features_v1.csv \
  --feature-root data/features/musicnet_e14_medium_cqt_hop512_v1 \
  --feature chroma --sample-rate 22050 --segment-seconds 10 \
  --coarse-top-k 50 --top-k 5 --reference-batch-size 64 \
  --output "${2:-results/runs/selected_retrieval_v1.csv}"
