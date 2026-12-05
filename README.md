# small-lrm-overthinking

**When do small reasoning models think themselves out of a correct answer, and can a stopping rule that needs no
gold answer catch it?**

Code, data and report for the DASE7506 (HKU) final research project "Settled but Still Thinking"
(report: `report/main.tex`). We sample thinking traces from Qwen3-0.6B, 1.7B and 4B and DeepSeek-R1-Distill-Qwen-1.5B, force an answer every ~128
thinking tokens ("answer trajectory"), label each trace as *never / kept / late / flip* (correct-then-wrong; flips are also reported for traces that end
their thinking within the token budget, since a truncated trace's last answer is forced at the cap), and
compare label-free stopping rules and a learned stabilisation detector against an oracle that stops at the first
correct answer, counting the tokens the probes themselves cost. A corruption test checks whether the final answer
still depends on a number in the thinking after the answer stabilises.

## Reproduce the main results on a CPU (about 10-25 minutes)
Every per-trace output of the GPU runs is committed under `results/`. From these, one script rebuilds every number,
table and figure in the report and checks 213 numbers transcribed from the text (listed in `src/verify.py`) against the recomputed ones (the tables are
generated from the same files, and the check also confirms that the transfer table's diagonal equals Table III).
```bash
git clone https://github.com/bob0612/small-lrm-overthinking && cd small-lrm-overthinking
python -m venv .venv && source .venv/bin/activate          # Python 3.12 or 3.13 (numpy 2.5 needs >= 3.12)
pip install -r requirements-cpu.txt
python -m pytest -q tests                                   # 4 CPU tests, ~5 s
bash scripts/reproduce_cpu.sh                               # ends with "213/213 claims match the report."
```
`scripts/reproduce_cpu.sh` runs, in order:
```bash
python -m src.analysis $RUNS --out results/summary     # RUNS = the four results/ folders
python -m src.extra    $RUNS --out results/summary     # model and dataset transfer, probe interval, detector, matched-loss curves, rule precision
python -m src.tables  results/summary/summary.json --out report/tables     # Tables I-VI
python -m src.figures results/summary/summary.json --out report/figures    # Figs. 1-5
python -m src.verify  results/summary/summary.json                         # paper value vs recomputed value
```
Run time: about 10 min in total on a 4-core cloud VM (`src.analysis` and `src.extra` take about 5 min each; single-threaded
Python); on a slow 2-core machine expect 20-25 min. `src/verify.py` lists each checked claim with the
section it comes from. With the pinned CPU requirements, `results/summary/*.json` and `report/tables/*.tex` come out
byte-identical to the committed files, and so do `report/figures/*.pdf` because the script sets
`SOURCE_DATE_EPOCH=0` and the figures are saved without creation dates; a different matplotlib version can change
the PDF bytes but not the plotted values. To build the PDF: `cd report && latexmk -pdf main.tex` (TeX Live with IEEEtran).

## Reproduce everything from scratch (GPU)
```bash
bash scripts/pod_setup.sh      # pip install -r requirements.txt
bash scripts/run_all.sh        # ~10 h on one A40: traces + probes and commitment test for 4 models, then reproduce_cpu.sh
bash scripts/run_all.sh --limit 5   # smoke test: 5 problems per dataset, writes to results-smoke/, runs only src.analysis
```
Hardware: one GPU with at least 40 GB (we used an NVIDIA A40 48 GB on RunPod, image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, CUDA 12.8, PyTorch 2.8, Python 3.11). Time: about 2 h per model
for the Qwen3 trajectories, 1 h in total for their commitment test, and 1.1 h for R1-Distill.

Sampling is stochastic and vLLM batching is not bit-exact across GPUs, so a fresh GPU run gives statistically
equivalent but not identical traces; expect the headline numbers to move by about their bootstrap CIs. The committed
`results/` are the exact outputs behind the report.

## Dependencies and versions
| File | For | Pins |
|---|---|---|
| `requirements.txt` | GPU runs | vllm 0.11.0, transformers 4.57.1, datasets 4.1.1, math-verify 0.8.0 |
| `requirements-cpu.txt` | CPU reproduction | math-verify 0.8.0, latex2sympy2_extended 1.10.2, sympy 1.14.0, matplotlib 3.11.2, numpy 2.5.3, pytest 9.1.1 |

vLLM 0.11.0 breaks with transformers 5.x, and `datasets` 5.x needs a newer `huggingface-hub`, hence the pins. The
`math-verify` version changes a few gradings, so keep 0.8.0 for exact numbers.

## Models, data and checkpoints
No model is trained or fine-tuned in this project, so there are no checkpoints of our own. The four models are public
checkpoints, downloaded automatically from the Hugging Face Hub at these exact revisions (pinned in
`scripts/run_all.sh`). Each `results/<model>/config.json` records the revision actually loaded as
`resolved_revision`; for the Qwen3 runs the `revision` argument was left empty and the Hub's main branch resolved to
the commits below, which `run_all.sh` now pins explicitly.

| Model | Revision |
|---|---|
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |

Data are downloaded automatically by `src/data.py` from the Hugging Face Hub: `openai/gsm8k` (test split, 500
problems sampled with seed 0), `HuggingFaceH4/MATH-500`, `HuggingFaceH4/aime_2024` and `math-ai/aime25`
(1,060 problems in total). R1-Distill uses its own chat template, which opens the `<think>` block itself; the
same prompt and settings are used for all models. No API keys or accounts are needed. The CPU reproduction needs no download at all: gold
answers are stored with each trace.

## Settings
Thinking mode, temperature 0.6, top-p 0.95, top-k 20 (also for R1-Distill), 2 samples per problem, a budget of
8,192 generated tokens for thinking and answer together, a greedy answer probe (at most 40 tokens) every ~128 tokens
(snapped back to a line end). Commitment test: up to 50 kept and all flip and late traces per model (sample 0, not
truncated, ever correct), cuts at 25/50/75/90% of the thinking, seed 0; pooled results are weighted by category share
with a trace-level stratified bootstrap. Threshold selection: 5-fold cross-validation grouped by problem (same folds
for every model), tolerances 0.5 and 2 points, 206 rules, selected on net cost with full thinking (no probes) as a
candidate; the detector's threshold is chosen the same way by an inner 4-fold CV. Net cost adds, for every probe a rule
reads up to its stop, 11 suffix tokens plus the answer (one token per character, plus one); a fixed budget pays only
for the one forced answer at its cap, and a rule with a minimum token count starts probing just in time.

## Layout
| Path | What it does |
|---|---|
| `src/data.py` | Loads GSM8K, MATH-500, AIME 2024 + 2025 from Hugging Face |
| `src/backend.py` | vLLM wrapper: thinking-mode sampling, greedy answer probes with log-probs, continuations |
| `src/run.py` | Samples traces, probes the answer every `--every` tokens, writes `traces.jsonl` and `config.json` |
| `src/grade.py` | `\boxed{}` extraction, normalisation, `math-verify` equivalence |
| `src/analysis.py` | Outcome categories, answer equivalence classes, stopping rules and their net cost, grouped 5-fold CV, bootstrap CIs (flip rates; paired held-out accuracy change and net saving of each selected rule), flip predictors, weighted commitment-test summary |
| `src/intervene.py` | Commitment test: corrupt the last number at 25/50/75/90% of the trace, continue, compare to clean resampling |
| `src/tables.py`, `src/figures.py` | LaTeX tables and figures for the report |
| `src/extra.py` | Threshold transfer between models (on held-out folds) and between GSM8K and MATH-500, probe-interval sensitivity, learned stabilisation detector, rule vs detector at matched held-out loss, rule precision |
| `src/verify.py` | Checks the numbers quoted in the report text against `summary.json` and `extra.json` |
| `scripts/` | `pod_setup.sh`, `run_all.sh` (GPU), `reproduce_cpu.sh` (CPU) |
| `tests/` | CPU tests with a fake character-level model (no GPU or download needed) |
| `report/` | IEEE-format LaTeX source of the paper, tables and figures |

## Outputs (in git)
| Path | Content |
|---|---|
| `results/summary/summary.json` | Main numbers (per model, per dataset, per MATH level, commitment test) |
| `results/summary/extra.json` | Threshold transfer, probe interval, detector and rule-precision results |
| `results/<model>/traces_probes.jsonl` | One line per trace: gold, natural answer, and every probe (position, answer, log-prob, hesitations). The thinking text is dropped to keep the repo small |
| `results/<model>/intervene.jsonl` | Commitment-test rows (trace, cut position, clean/corrupt, answer, forced flag) |
| `results/<model>/config.json` | Exact model revision, vLLM version and run arguments |

`<model>` is one of `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b` and `r1-distill-1.5b`.

`src/intervene.py` needs the full thinking text, so it reads `traces.jsonl` (about 100 MB per model) written by
`src/run.py`; that file is not in git and is regenerated by `scripts/run_all.sh`. The analysis falls back to
`traces_probes.jsonl` when `traces.jsonl` is absent.

## Compute
One NVIDIA A40 on RunPod for about 10 hours.

## AI use
Code and drafting were done with help from an AI assistant (Claude, Anthropic). All numbers come from the scripts
in this repository.
