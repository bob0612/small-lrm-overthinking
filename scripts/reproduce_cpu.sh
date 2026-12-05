#!/usr/bin/env bash
# Rebuild every number, table and figure in the report from the per-trace outputs in results/ (CPU only, about 10 min on 4 cores,
# 20-25 min on a slow 2-core machine),
# then check the recomputed numbers against the values printed in the report.
set -euo pipefail
export SOURCE_DATE_EPOCH=0   # byte-identical figure PDFs
cd "$(dirname "$0")/.."
RUNS=$(ls -d results/qwen3-0.6b results/qwen3-1.7b results/qwen3-4b results/r1-distill-1.5b 2>/dev/null)
python -m src.analysis $RUNS --out results/summary
python -m src.extra    $RUNS --out results/summary   # model and dataset transfer, probe interval, detector, matched-loss curves, rule precision
python -m src.tables  results/summary/summary.json --out report/tables
python -m src.figures results/summary/summary.json --out report/figures
python -m src.verify  results/summary/summary.json
