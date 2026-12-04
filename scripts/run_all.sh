#!/usr/bin/env bash
# Full GPU pipeline: answer trajectories for three Qwen3 sizes and R1-Distill-Qwen-1.5B, the commitment test, then analysis, check,
# tables and figures. About 10 hours on one A40 (48 GB).
# Usage: bash scripts/run_all.sh            # full run, as in the report
#        bash scripts/run_all.sh --limit 5  # smoke test (extra args go to src/run.py); writes to results-smoke/
#                                           # and skips the check against the report's numbers
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} TOKENIZERS_PARALLELISM=false
declare -A REV=(
  [0.6B]=c1899de289a04d12100db370d81485cdf75e47ca
  [1.7B]=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
  [4B]=1cfa9a7208912126459214e8b04321603b3df60c
)
declare -A HF=([0.6B]=Qwen/Qwen3-0.6B [1.7B]=Qwen/Qwen3-1.7B [4B]=Qwen/Qwen3-4B
               [r1]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
declare -A OUT=([0.6B]=qwen3-0.6b [1.7B]=qwen3-1.7b [4B]=qwen3-4b [r1]=r1-distill-1.5b)
REV[r1]=ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562
ROOT=results
[ $# -gt 0 ] && ROOT=results-smoke   # a partial run must not overwrite the committed results
mkdir -p $ROOT
for m in 0.6B 1.7B 4B r1; do
  out=$ROOT/${OUT[$m]}
  python -m src.run --model ${HF[$m]} --revision ${REV[$m]} --datasets gsm8k math500 aime --n 2 \
    --max-think 8192 --every 128 --seed 0 --out $out --limit 500 "$@" 2>&1 | tee -a $ROOT/log-${OUT[$m]}.txt
  python -m src.intervene --run $out --per-category 50 --seed 0 2>&1 | tee -a $ROOT/log-${OUT[$m]}.txt
done
if [ "$ROOT" = results ]; then
  bash scripts/reproduce_cpu.sh
else
  RUNS=$(ls -d $ROOT/*/)
  python -m src.analysis $RUNS --out $ROOT/summary
  echo "smoke test done: $ROOT/summary/summary.json"
fi
