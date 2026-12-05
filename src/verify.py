"""Check the numbers quoted in the report against results/summary/{summary,extra}.json.

Usage:  python -m src.verify results/summary/summary.json
Prints one line per claim (paper value, recomputed value) and exits with status 1 if any claim does not match
after rounding to the precision the paper prints. Tables are generated from the same files by src.tables, so the
claims here cover the numbers written into the text.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

Q = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"]
R1 = "r1-distill-1.5b"
ALL = Q + [R1]


def pct(x):
    return 100 * x


def saved(d, tok):
    return 100 * (1 - tok / d["tokens_end"])


def cv(s, ds="all", tol="0.005"):
    d = s[ds]
    return d["cv"] if tol == "0.005" else d["cv_by_tolerance"][tol]


def insample_best(s, tol=0.005):
    a = s["all"]
    ok = [r["tokens"] for r in a["rules"] if r["acc"] >= a["acc_end"] - tol]
    return saved(a, min(ok))


def iv(s, block):
    return s["intervene"][block]


def oriented(s, f):
    a = s["all"]["flip_predictors"][f]["auc_flip_vs_kept"]
    return max(a, 1 - a)


def matched(E, m, L):
    """Net saving (%) of rule and detector at held-out loss L (points), interpolated along their tolerance curves
    (upper envelope, starting from full thinking at the origin)."""
    out = []
    for kind in ("rule", "detector"):
        pts = sorted([(0.0, 0.0)] + [(-100 * v["delta_acc"], 100 * v["net_saved"]) for v in E["curve"][m][kind].values()])
        xs, ys = [p[0] for p in pts], np.maximum.accumulate([p[1] for p in pts])
        out.append(float(np.interp(L, xs, ys)))
    return out


def tr(E, kind, tol, src, dst):
    T = E["transfer"] if kind == "rule" else E["detector"]["transfer"]
    return T[tol][f"{src}->{dst}"]


# Per-model claims: (where, description, fn(S[m], E, m), {model: paper value}, decimals)
CLAIMS = [
    ("Abs/V-A", "accuracy of full thinking (%)", lambda s, E, m: pct(s["all"]["acc_end"]),
     {Q[0]: 71.6, Q[1]: 86.4, Q[2]: 92.0, R1: 81.5}, 1),
    ("V-A", "never-correct traces (%)", lambda s, E, m: pct(s["all"]["categories"]["never"] / s["all"]["n_traces"]),
     {Q[0]: 22.7}, 1),
    ("Abs/V-A", "flip rate (%)", lambda s, E, m: pct(s["all"]["flip_rate"]), {Q[0]: 5.7, Q[1]: 2.6, Q[2]: 1.7, R1: 5.0}, 1),
    ("V-A", "flip rate CI low (%)", lambda s, E, m: pct(s["all"]["flip_rate_ci"][0]),
     {Q[0]: 4.7, Q[1]: 1.9, Q[2]: 1.1, R1: 4.1}, 1),
    ("V-A", "flip rate CI high (%)", lambda s, E, m: pct(s["all"]["flip_rate_ci"][1]),
     {Q[0]: 6.8, Q[1]: 3.4, Q[2]: 2.4, R1: 6.1}, 1),
    ("V-A", "flips among ever-correct traces (%)", lambda s, E, m: pct(s["all"]["flip_share_of_ever_correct"]),
     {Q[0]: 7.4, Q[1]: 2.9, Q[2]: 1.8}, 1),
    ("V-A", "oracle accuracy gain (pp)", lambda s, E, m: pct(s["all"]["acc_oracle"] - s["all"]["acc_end"]),
     {Q[0]: 5.7, Q[1]: 2.6, Q[2]: 1.7}, 1),
    ("Abs/V-A", "thinking after first correct probe (%)",
     lambda s, E, m: pct(s["all"]["mean_wasted_fraction_after_first_correct"]), {Q[0]: 58, Q[1]: 71, Q[2]: 75, R1: 67}, 0),
    ("Abs/V-A", "oracle thinking-token saving (%)", lambda s, E, m: saved(s["all"], s["all"]["tokens_oracle"]),
     {Q[0]: 36, Q[1]: 54, Q[2]: 62, R1: 51}, 0),
    ("V-A", "forced-answer accuracy at half the trace (%)", lambda s, E, m: pct(s["all"]["trajectory"][10]),
     {Q[0]: 42, Q[2]: 81}, 0),
    ("V-A", "mean thinking tokens, hundreds", lambda s, E, m: s["all"]["tokens_end"] / 100,
     {Q[0]: 30, Q[1]: 32, Q[2]: 31}, 0),
    ("V-A", "flips that hit the token budget", lambda s, E, m: s["all"]["flips_truncated"],
     {Q[0]: 45, Q[1]: 22, Q[2]: 14}, 0),
    ("Abs/V-A/E", "flip rate, traces that end naturally (%)", lambda s, E, m: pct(s["all"]["flip_rate_natural"]),
     {Q[0]: 4.2, Q[1]: 1.8, Q[2]: 1.2, R1: 3.4}, 1),
    ("V-A", "natural flip rate CI low (%)", lambda s, E, m: pct(s["all"]["flip_rate_natural_ci"][0]),
     {Q[0]: 3.3, Q[1]: 1.1, Q[2]: 0.6}, 1),
    ("V-A", "natural flip rate CI high (%)", lambda s, E, m: pct(s["all"]["flip_rate_natural_ci"][1]),
     {Q[0]: 5.3, Q[1]: 2.5, Q[2]: 1.8}, 1),
    ("V-A", "MATH-500 level-5 flip rate, all traces (%)", lambda s, E, m: pct(s["math500-L5"]["flip_rate"]), {Q[0]: 11.6}, 1),
    ("V-A", "MATH-500 level-5 truncated (%)", lambda s, E, m: pct(s["math500-L5"]["truncated"]), {Q[0]: 43}, 0),
    ("V-A", "MATH-500 level-5 flip rate, natural (%)", lambda s, E, m: pct(s["math500-L5"]["flip_rate_natural"]),
     {Q[0]: 7.8}, 1),
    ("V-A", "MATH-500 levels 1-4 natural flip rate, min (%)",
     lambda s, E, m: pct(min(s[f"math500-L{i}"]["flip_rate_natural"] for i in range(1, 5))), {Q[0]: 3.6}, 1),
    ("V-A", "MATH-500 levels 1-4 natural flip rate, max (%)",
     lambda s, E, m: pct(max(s[f"math500-L{i}"]["flip_rate_natural"] for i in range(1, 5))), {Q[0]: 5.9}, 1),
    ("V-A", "MATH-500 max natural flip rate over levels (%)",
     lambda s, E, m: pct(max(s[f"math500-L{i}"]["flip_rate_natural"] for i in range(1, 6))), {Q[1]: 1.6, Q[2]: 1.2}, 1),
    ("V-A", "GSM8K flip rate (%)", lambda s, E, m: pct(s["gsm8k"]["flip_rate"]), {Q[0]: 4.3, Q[1]: 2.9, Q[2]: 1.9}, 1),
    ("V-A", "GSM8K natural flip rate (%)", lambda s, E, m: pct(s["gsm8k"]["flip_rate_natural"]), {Q[1]: 2.6, Q[2]: 1.7}, 1),
    ("V-A", "MATH-500 natural flip rate (%)", lambda s, E, m: pct(s["math500"]["flip_rate_natural"]), {Q[1]: 0.9, Q[2]: 0.6}, 1),
    ("V-A", "token AUC including truncated traces", lambda s, E, m: s["all"]["flip_predictors_incl_truncated"]
     ["tokens_so_far"]["auc_flip_vs_kept"], {Q[0]: 0.63}, 2),
    ("V-A", "mean confidence of flips at first correct",
     lambda s, E, m: s["all"]["flip_predictors"]["conf_at_first_correct"]["mean_flip"], {Q[0]: 0.47}, 2),
    ("V-A", "mean confidence of kept at first correct",
     lambda s, E, m: s["all"]["flip_predictors"]["conf_at_first_correct"]["mean_kept"], {Q[0]: 0.72}, 2),
    ("V-A/E", "AUC, answer confidence (oriented)", lambda s, E, m: oriented(s, "conf_at_first_correct"),
     {Q[0]: 0.74, Q[1]: 0.56, Q[2]: 0.51, R1: 0.65}, 2),
    ("V-A/E", "AUC, thinking tokens so far (oriented)", lambda s, E, m: oriented(s, "tokens_so_far"),
     {Q[0]: 0.59, Q[1]: 0.57, R1: 0.53}, 2),
    ("V-A", "mean tokens at first correct, flips, tens",
     lambda s, E, m: s["all"]["flip_predictors"]["tokens_so_far"]["mean_flip"] / 10, {Q[0]: 104}, 0),
    ("V-A", "mean tokens at first correct, kept, tens",
     lambda s, E, m: s["all"]["flip_predictors"]["tokens_so_far"]["mean_kept"] / 10, {Q[0]: 67}, 0),
    ("V-A", "AUC, hesitations (oriented)", lambda s, E, m: oriented(s, "hesitations_per_1k_tokens_so_far"),
     {Q[2]: 0.64}, 2),
    ("V-A", "AUC, difficulty, reversed (low difficulty predicts a flip)",
     lambda s, E, m: 1 - s["all"]["flip_predictors"]["difficulty_level"]["auc_flip_vs_kept"], {Q[1]: 0.62, Q[2]: 0.62}, 2),
    ("V-A", "natural flips (n)", lambda s, E, m: s["all"]["flip_predictors"]["difficulty_level"]["n_flip"],
     {Q[1]: 33, Q[2]: 22}, 0),
    # Label-free stopping (Table III and text); accuracy changes against unrounded full-thinking accuracy
    ("V-B", "CV rule net saving at 0.5 pp (%)", lambda s, E, m: saved(s["all"], cv(s)["net_tokens"]),
     {Q[0]: 2.1, Q[2]: 6.5, R1: 20.3}, 1),
    ("V-B", "CV rule thinking saving at 0.5 pp (%)", lambda s, E, m: saved(s["all"], cv(s)["tokens"]),
     {Q[2]: 15.8, R1: 28.5}, 1),
    ("V-B", "CV rule picks full thinking, folds at 0.5 pp", lambda s, E, m: sum(p == "full" for p in cv(s)["picks"]),
     {Q[0]: 3, Q[1]: 5}, 0),
    ("V-E", "CV rule accuracy change at 0.5 pp (pp)", lambda s, E, m: pct(cv(s)["delta_acc"]), {R1: -0.8}, 1),
    ("V-B", "CV rule accuracy change at 0.5 pp (pp)", lambda s, E, m: pct(cv(s)["delta_acc"]), {Q[2]: -0.7}, 1),
    ("V-B", "CV rule accuracy change at 0.5 pp, CI low", lambda s, E, m: cv(s)["delta_acc_ci"][0], {Q[2]: -1.2}, 1),
    ("V-B", "CV rule accuracy change at 0.5 pp, CI high", lambda s, E, m: cv(s)["delta_acc_ci"][1], {Q[2]: -0.2}, 1),
    ("V-B", "CV rule accuracy change at 2 pp (pp)", lambda s, E, m: pct(cv(s, tol="0.02")["delta_acc"]), {Q[0]: -1.7}, 1),
    ("V-B", "CV rule accuracy change at 2 pp, CI low", lambda s, E, m: cv(s, tol="0.02")["delta_acc_ci"][0], {Q[0]: -2.5}, 1),
    ("V-B", "CV rule accuracy change at 2 pp, CI high", lambda s, E, m: cv(s, tol="0.02")["delta_acc_ci"][1], {Q[0]: -0.8}, 1),
    ("V-B", "CV rule net saving at 2 pp, CI low", lambda s, E, m: cv(s, tol="0.02")["net_saved_ci"][0], {Q[0]: 25.7}, 1),
    ("V-B", "CV rule net saving at 2 pp, CI high", lambda s, E, m: cv(s, tol="0.02")["net_saved_ci"][1], {Q[0]: 28.7}, 1),
    ("V-B", "CV rule net saving at 2 pp (%)", lambda s, E, m: saved(s["all"], cv(s, tol="0.02")["net_tokens"]),
     {Q[0]: 27.3, Q[1]: 10.2, Q[2]: 19.0, R1: 31.4}, 1),
    ("V-B", "0.6B at 2 pp picks a 4,096-token budget in every fold",
     lambda s, E, m: float(all(p == "fixed{'B': 4096}" for p in cv(s, tol="0.02")["picks"])), {Q[0]: 1}, 0),
    ("V-E", "CV rule thinking saving at 2 pp (%)", lambda s, E, m: saved(s["all"], cv(s, tol="0.02")["tokens"]),
     {R1: 37.6}, 1),
    ("V-E", "CV rule accuracy change at 2 pp (pp)", lambda s, E, m: pct(cv(s, tol="0.02")["delta_acc"]), {R1: -1.6}, 1),
    ("V-B", "GSM8K CV net saving at 0.5 pp (%)", lambda s, E, m: saved(s["gsm8k"], cv(s, "gsm8k")["net_tokens"]),
     {Q[0]: 12, Q[1]: 16, Q[2]: 31}, 0),
    ("V-B", "MATH-500 CV picks full thinking at 0.5 pp (folds)",
     lambda s, E, m: sum(p == "full" for p in cv(s, "math500")["picks"]), {Q[0]: 5, Q[1]: 5}, 0),
    ("V-B", "detector probe-level AUC", lambda s, E, m: E["detector"]["per_model"][m]["probe_auc"],
     {Q[0]: 0.87, Q[1]: 0.86, Q[2]: 0.87}, 2),
    ("V-B", "detector net saving at 0.5 pp (%)", lambda s, E, m: pct(E["detector"]["per_model"][m]["0.005"]["net_saved"]),
     {Q[0]: 0.0, Q[1]: 0.0, Q[2]: 2.3}, 1),
    ("V-B", "detector picks full thinking at 0.5 pp (folds)",
     lambda s, E, m: sum(t is None for t in E["detector"]["per_model"][m]["0.005"]["thresholds"]), {Q[0]: 5, Q[1]: 5}, 0),
    ("V-B", "rule tuned on 0.6B (2 pp), accuracy change (pp)",
     lambda s, E, m: pct(tr(E, "rule", "0.02", Q[0], m)["delta_acc"]), {Q[1]: -3.5, Q[2]: -3.2}, 1),
    ("V-B", "detector trained on 0.6B (2 pp), accuracy change (pp)",
     lambda s, E, m: pct(tr(E, "det", "0.02", Q[0], m)["delta_acc"]), {Q[1]: -3.3}, 1),
    ("V-B", "rule at matched loss saves more than detector (interpolated, 0.5-3 pp)",
     lambda s, E, m: float(all(matched(E, m, L)[0] > matched(E, m, L)[1] for L in (0.5, 1, 1.5, 2, 3))),
     {Q[0]: 1, Q[1]: 1, R1: 1}, 0),
    ("V-B", "4B: neither dominates at matched loss (rule ahead at some, detector at others)",
     lambda s, E, m: float(len({matched(E, m, L)[0] > matched(E, m, L)[1] for L in (0.5, 1, 1.5, 2, 3)}) == 2),
     {Q[2]: 1}, 0),
    # Probe interval (Table VI and text)
    ("V-B/D", "probe overhead at 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["probe_overhead"]),
     {m: 3 for m in ALL}, 0),
    ("V-B", "CV net saving at 0.5 pp, every 512 tokens (%)",
     lambda s, E, m: pct(E["interval"][m]["512"]["cv_net_saved_0.005"]), {Q[0]: 9.0, Q[1]: 2.1, Q[2]: 11.1}, 1),
    ("V-D", "accuracy change at 0.5 pp, every 512 tokens (pp)",
     lambda s, E, m: pct(E["interval"][m]["512"]["cv_delta_acc_0.005"]), {Q[1]: -0.9}, 1),
    ("V-D", "net saving at 2 pp is highest at 128 tokens",
     lambda s, E, m: float(max(E["interval"][m], key=lambda k: E["interval"][m][k]["cv_net_saved_0.02"]) == "128"),
     {Q[0]: 1}, 0),
    ("V-D", "flip rate, probe every 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["flip_rate"]),
     {Q[0]: 3.8}, 1),
    ("V-D", "oracle saving, probe every 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["oracle_saved"]),
     {Q[0]: 28, Q[1]: 46, Q[2]: 53}, 0),
    # Commitment test (Table V and text)
    ("V-C", "kept after stabilisation, clean change (%)", lambda s, E, m: pct(iv(s, "kept_after_stabilization")["clean"]),
     {Q[0]: 1.6, Q[1]: 0.7}, 1),
    ("V-C", "kept before stabilisation, clean change (%)",
     lambda s, E, m: pct(iv(s, "kept_before_stabilization")["clean"]), {Q[1]: 2.1, Q[2]: 0}, 1),
    ("V-C", "kept before stabilisation, clean change, 0.6B (%)",
     lambda s, E, m: pct(iv(s, "kept_before_stabilization")["clean"]), {Q[0]: 17}, 0),
    ("V-C", "kept before stabilisation, pairs", lambda s, E, m: iv(s, "kept_before_stabilization")["n_pairs"], {Q[2]: 32}, 0),
    ("V-C", "kept before stabilisation, corrupt change (%)",
     lambda s, E, m: pct(iv(s, "kept_before_stabilization")["corrupt"]), {Q[2]: 0}, 1),
    ("V-C", "kept before stabilisation effect, CI low (pp)",
     lambda s, E, m: pct(iv(s, "kept_before_stabilization")["ci"][0]), {Q[1]: 0.0}, 1),
    ("V-C", "mean stabilisation point (% of trace)", lambda s, E, m: pct(s["all"]["mean_stabilization_fraction"]),
     {Q[0]: 54, Q[1]: 39, Q[2]: 32}, 0),
    ("V-C/E", "weighted effect (pp)", lambda s, E, m: pct(iv(s, "weighted")["effect"]),
     {Q[0]: -0.5, Q[1]: 1.8, Q[2]: -0.5, R1: 3.0}, 1),
    ("V-C/E", "weighted effect CI low (pp)", lambda s, E, m: pct(iv(s, "weighted")["ci"][0]),
     {Q[0]: -3.7, Q[1]: -0.3, Q[2]: -2.2, R1: -0.9}, 1),
    ("V-C/E", "weighted effect CI high (pp)", lambda s, E, m: pct(iv(s, "weighted")["ci"][1]),
     {Q[0]: 2.5, Q[1]: 4.2, Q[2]: 1.1, R1: 6.7}, 1),
    ("V-C/E", "flip-trace effect (pp)", lambda s, E, m: pct(iv(s, "by_category")["flip"]["effect"]),
     {Q[1]: 13.2, R1: 11.9}, 1),
    ("V-C/E", "flip-trace effect CI low", lambda s, E, m: pct(iv(s, "by_category")["flip"]["ci"][0]),
     {Q[1]: 1.9, R1: 2.4}, 1),
    ("V-C/E", "flip-trace effect CI high", lambda s, E, m: pct(iv(s, "by_category")["flip"]["ci"][1]),
     {Q[1]: 25.0, R1: 21.3}, 1),
    ("V-C", "flip traces: accuracy after corruption minus clean (pp)",
     lambda s, E, m: -pct(iv(s, "by_category")["flip"]["acc_drop"]), {Q[1]: 7.5}, 1),
    ("V-C", "flip share of tested population (%)",
     lambda s, E, m: pct(iv(s, "population")["flip"] / sum(iv(s, "population").values())), {Q[1]: 1.6}, 1),
    ("V-C", "unweighted effect (pp)", lambda s, E, m: pct(iv(s, "unweighted")["effect"]), {Q[1]: 4.2}, 1),
    ("V-C", "unweighted effect CI low", lambda s, E, m: pct(iv(s, "unweighted")["ci"][0]), {Q[1]: 1.1}, 1),
    ("V-C", "unweighted effect CI high", lambda s, E, m: pct(iv(s, "unweighted")["ci"][1]), {Q[1]: 7.5}, 1),
    ("V-E", "rule fires before the end (%)", lambda s, E, m: pct(E["precision"][m]["fires_early"]),
     {Q[0]: 62, Q[1]: 85, Q[2]: 84, R1: 54}, 0),
    ("V-E", "answer at rule stop is final (%)", lambda s, E, m: pct(E["precision"][m]["stop_equals_final"]),
     {Q[0]: 81, Q[1]: 87, Q[2]: 89, R1: 93}, 0),
    ("VI-C", "probe noise at end of thinking (%)", lambda s, E, m: pct(s["all"]["probe_noise_at_end"]),
     {Q[0]: 4.2, Q[1]: 1.1, Q[2]: 0.5, R1: 4.2}, 1),
    ("VI-C", "probe noise on MATH-500 (%)", lambda s, E, m: pct(s["math500"]["probe_noise_at_end"]),
     {Q[0]: 8.4, R1: 8.8}, 1),
]


def rng(vals, lo, hi, dec):
    return round(min(vals), dec) == lo and round(max(vals), dec) == hi


# Claims that are ranges over models: (where, description, fn(S, E) -> list of values, (low, high), decimals)
RANGES = [
    ("V-B", "probe overhead at 128 tokens (%)", lambda S, E: [pct(S[m]["all"]["probe_overhead"]) for m in ALL],
     (12, 13), 0),
    ("IV", "truncated traces (%)", lambda S, E: [pct(S[m]["all"]["truncated"]) for m in ALL], (11, 16), 0),
    ("IV", "truncated AIME traces (%)", lambda S, E: [pct(S[m]["aime"]["truncated"]) for m in ALL], (70, 79), 0),
    ("Abs", "CV rule net saving at 0.5 pp, Qwen3 (%)",
     lambda S, E: [saved(S[m]["all"], cv(S[m])["net_tokens"]) for m in Q], (0, 7), 0),
    ("Abs", "CV rule net saving at 2 pp, Qwen3 (%)",
     lambda S, E: [saved(S[m]["all"], cv(S[m], tol="0.02")["net_tokens"]) for m in Q], (10, 27), 0),
    ("V-B", "GSM8K CV loss at 0.5 pp, Qwen3 (pp)",
     lambda S, E: [-pct(cv(S[m], "gsm8k")["delta_acc"]) for m in Q], (0.6, 0.8), 1),
    ("V-B", "GSM8K-tuned rules on MATH-500 at 0.5 pp, loss (pp)",
     lambda S, E: [-pct(E["datasets"][m]["0.005"]["gsm8k->math500"]["delta_acc"]) for m in Q], (3.1, 8.1), 1),
    ("V-B", "MATH-500-tuned rules on GSM8K, max loss over models and tolerances (pp)",
     lambda S, E: [max(-pct(E["datasets"][m][t]["math500->gsm8k"]["delta_acc"]) for m in ALL for t in ("0.005", "0.02"))],
     (0.9, 0.9), 1),
    ("V-B", "rules from 1.7B/4B on other Qwen3, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.02", a, b)["delta_acc"]) for a in Q[1:] for b in Q if a != b], (1.5, 2.1), 1),
    ("V-B", "rules from 1.7B/4B on other Qwen3, net saving (%)",
     lambda S, E: [pct(tr(E, "rule", "0.02", a, b)["net_saved"]) for a in Q[1:] for b in Q if a != b], (11, 16), 0),
    ("V-B", "detector from 1.7B/4B on other Qwen3, loss (pp)",
     lambda S, E: [-pct(tr(E, "det", "0.02", a, b)["delta_acc"]) for a in Q[1:] for b in Q if a != b], (0.8, 1.9), 1),
    ("Tab. IV", "transfer diagonal equals Table III (rule and detector, both tolerances)",
     lambda S, E: [float(abs(tr(E, k, t, m, m)["delta_acc"] - (cv(S[m], tol=t)["delta_acc"] if k == "rule" else
                                                               E["detector"]["per_model"][m][t]["delta_acc"])) < 1e-6)
                   for m in ALL for k in ("rule", "det") for t in ("0.005", "0.02")], (1, 1), 0),
    ("V-E", "R1-tuned rule on Qwen3 at 2 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.02", R1, m)["delta_acc"]) for m in Q], (6.3, 7.2), 1),
    ("V-E", "R1-tuned rule on Qwen3 at 0.5 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.005", R1, m)["delta_acc"]) for m in Q], (5.4, 6.6), 1),
    ("V-E", "R1-trained detector on Qwen3 at 2 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "det", "0.02", R1, m)["delta_acc"]) for m in Q], (11, 24), 0),
    ("V-E", "Qwen3-tuned rules on R1 at 2 pp, max net saving (%)",
     lambda S, E: [max(pct(tr(E, "rule", "0.02", m, R1)["net_saved"]) for m in Q)], (24, 24), 0),
    ("V-E", "Qwen3-tuned rules on R1 at 2 pp, max loss (pp)",
     lambda S, E: [max(-pct(tr(E, "rule", "0.02", m, R1)["delta_acc"]) for m in Q)], (1.2, 1.2), 1),
    ("V-C", "commitment population, kept", lambda S, E: [iv(S[m], "population")["kept"] for m in ALL], (707, 904), 0),
    ("V-C", "commitment population, flip", lambda S, E: [iv(S[m], "population")["flip"] for m in ALL], (9, 38), 0),
    ("V-C", "commitment population, late", lambda S, E: [iv(S[m], "population")["late"] for m in ALL], (6, 21), 0),
    ("V-C", "commitment traces tested", lambda S, E: [iv(S[m], "weighted")["n_traces"] for m in ALL], (65, 109), 0),
    ("V-C", "kept after stabilisation, clean change (%)",
     lambda S, E: [pct(iv(S[m], "kept_after_stabilization")["clean"]) for m in ALL], (0.7, 1.6), 1),
    ("V-C", "forced continuations, Qwen3 (%)",
     lambda S, E: [pct(x) for m in Q for x in iv(S[m], "forced_range")], (2, 18), 0),
    ("V-E", "forced continuations, R1-Distill (%)", lambda S, E: [pct(x) for x in iv(S[R1], "forced_range")], (10, 26), 0),
    ("VI-B", "mean stabilisation point (% of trace)",
     lambda S, E: [pct(S[m]["all"]["mean_stabilization_fraction"]) for m in Q], (32, 54), 0),
    ("V-B", "net-saving CI half-widths, Table III rules and detectors that probe (points)",
     lambda S, E: [w for m in ALL for d in [cv(S[m]), cv(S[m], tol="0.02")] + [E["detector"]["per_model"][m][t] for t in ("0.005", "0.02")]
                   for w in [(100 * (1 - d["net_tokens"] / S[m]["all"]["tokens_end"]) if "net_tokens" in d else 100 * d["net_saved"])
                             - d["net_saved_ci"][0], d["net_saved_ci"][1] - (100 * (1 - d["net_tokens"] / S[m]["all"]["tokens_end"])
                             if "net_tokens" in d else 100 * d["net_saved"])] if d["net_saved_ci"][1] > d["net_saved_ci"][0]], (1, 3), 0),
    ("V-A", "share of flips that hit the token budget (%)",
     lambda S, E: [pct(S[m]["all"]["flips_truncated"] / S[m]["all"]["categories"]["flip"]) for m in ALL], (37, 41), 0),
    ("V-A", "GSM8K truncated, Qwen3 (%)", lambda S, E: [pct(S[m]["gsm8k"]["truncated"]) for m in Q], (1, 2), 0),
    ("IV", "traces whose answer was cut by the budget",
     lambda S, E: [sum(S[m]["all"]["answer_cut"] for m in ALL)], (113, 113), 0),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/summary/summary.json"
    S = json.load(open(path))
    E = json.load(open(os.path.join(os.path.dirname(path), "extra.json")))
    bad = n = 0
    print(f"{'where':8} {'claim':55} {'model':16} {'paper':>8} {'recomputed':>11}")
    for where, desc, fn, paper, dec in CLAIMS:
        for m, want in paper.items():
            got = round(fn(S[m], E, m), dec) + 0.0
            ok = abs(got - want) < 10 ** (-dec) / 2 + 1e-9
            bad += not ok
            n += 1
            print(f"{where:8} {desc:55} {m:16} {want:8.{dec}f} {got:11.{dec}f}  {'ok' if ok else 'MISMATCH'}")
    for where, desc, fn, (lo, hi), dec in RANGES:
        vals = fn(S, E)
        ok = rng(vals, lo, hi, dec)
        bad += not ok
        n += 1
        got = f"{min(vals):.{dec}f}-{max(vals):.{dec}f}"
        print(f"{where:8} {desc:55} {'range':16} {f'{lo}-{hi}':>8} {got:>11}  {'ok' if ok else 'MISMATCH'}")
    print(f"\n{n - bad}/{n} claims match the report.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
