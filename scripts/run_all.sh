#!/usr/bin/env bash
# Full GPU pipeline: answer trajectories for three Qwen3 sizes, the commitment test, then analysis, check,
# tables and figures. About 9 hours on one A40 (48 GB).
# Usage: bash scripts/run_all.sh            # full run, as in the report
#        bash scripts/run_all.sh --limit 5  # smoke test (extra args go to src/run.py)
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf} TOKENIZERS_PARALLELISM=false
declare -A REV=(
  [0.6B]=c1899de289a04d12100db370d81485cdf75e47ca
  [1.7B]=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
  [4B]=1cfa9a7208912126459214e8b04321603b3df60c
)
for m in 0.6B 1.7B 4B; do
  out=results/qwen3-${m,,}
  python -m src.run --model Qwen/Qwen3-$m --revision ${REV[$m]} --datasets gsm8k math500 aime --n 2 \
    --max-think 8192 --every 128 --seed 0 --out $out --limit 500 "$@" 2>&1 | tee -a results/log-qwen3-${m,,}.txt
  python -m src.intervene --run $out --per-category 50 --seed 0 2>&1 | tee -a results/log-qwen3-${m,,}.txt
done
bash scripts/reproduce_cpu.sh
