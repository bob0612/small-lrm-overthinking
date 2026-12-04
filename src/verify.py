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
    ("V-A", "MATH-500 level-5 flip rate (%)", lambda s, E, m: pct(s["math500-L5"]["flip_rate"]), {Q[0]: 11.6}, 1),
    ("V-A", "MATH-500 levels 1-4 flip rate, min (%)",
     lambda s, E, m: pct(min(s[f"math500-L{i}"]["flip_rate"] for i in range(1, 5))), {Q[0]: 4.8}, 1),
    ("V-A", "MATH-500 levels 1-4 flip rate, max (%)",
     lambda s, E, m: pct(max(s[f"math500-L{i}"]["flip_rate"] for i in range(1, 5))), {Q[0]: 6.7}, 1),
    ("V-A", "MATH-500 max flip rate over levels (%)",
     lambda s, E, m: pct(max(s[f"math500-L{i}"]["flip_rate"] for i in range(1, 6))), {Q[1]: 3.5, Q[2]: 2.6}, 1),
    ("V-A", "GSM8K flip rate (%)", lambda s, E, m: pct(s["gsm8k"]["flip_rate"]), {Q[0]: 4.3, Q[1]: 2.9, Q[2]: 1.9}, 1),
    ("V-A", "mean confidence of flips at first correct",
     lambda s, E, m: s["all"]["flip_predictors"]["conf_at_first_correct"]["mean_flip"], {Q[0]: 0.45}, 2),
    ("V-A", "mean confidence of kept at first correct",
     lambda s, E, m: s["all"]["flip_predictors"]["conf_at_first_correct"]["mean_kept"], {Q[0]: 0.72}, 2),
    ("V-A/E", "AUC, answer confidence (oriented)", lambda s, E, m: oriented(s, "conf_at_first_correct"),
     {Q[0]: 0.76, Q[2]: 0.58, R1: 0.68}, 2),
    ("V-A/E", "AUC, thinking tokens so far", lambda s, E, m: oriented(s, "tokens_so_far"),
     {Q[0]: 0.63, Q[1]: 0.62, R1: 0.59}, 2),
    ("V-A", "mean tokens at first correct, flips, hundreds",
     lambda s, E, m: s["all"]["flip_predictors"]["tokens_so_far"]["mean_flip"] / 10, {Q[0]: 149, Q[1]: 142, Q[2]: 144}, 0),
    ("V-A", "mean tokens at first correct, kept, tens",
     lambda s, E, m: s["all"]["flip_predictors"]["tokens_so_far"]["mean_kept"] / 10, {Q[0]: 76, Q[1]: 76, Q[2]: 76}, 0),
    ("V-A", "AUC, hesitations (oriented)", lambda s, E, m: oriented(s, "hesitations_per_1k_tokens_so_far"),
     {Q[2]: 0.64}, 2),
    # Label-free stopping (Table III and text)
    ("V-B", "CV rule thinking saving at 0.5 pp (%)", lambda s, E, m: saved(s["all"], cv(s)["tokens"]),
     {Q[0]: 7.8, Q[1]: 4.7, Q[2]: 16.1, R1: 29.2}, 1),
    ("V-B", "CV rule accuracy change at 0.5 pp (pp)", lambda s, E, m: pct(cv(s)["acc"] - s["all"]["acc_end"]),
     {Q[0]: -0.8, Q[1]: -0.6, Q[2]: -0.9, R1: -0.7}, 1),
    ("V-B", "CV rule net saving at 0.5 pp (%)", lambda s, E, m: saved(s["all"], cv(s)["net_tokens"]),
     {Q[0]: -3.4, Q[1]: -7.2, Q[2]: 5.8, R1: 20.1}, 1),
    ("V-B", "in-sample best rule within 0.5 pp, saving (%)", lambda s, E, m: insample_best(s),
     {Q[0]: 5.0, Q[1]: 4.5, Q[2]: 14.4}, 1),
    ("V-B", "CV rule thinking saving at 2 pp (%)", lambda s, E, m: saved(s["all"], cv(s, tol="0.02")["tokens"]),
     {Q[0]: 27.5, Q[1]: 20.1, Q[2]: 27.4, R1: 38.6}, 1),
    ("V-B", "CV rule net saving at 2 pp (%)", lambda s, E, m: saved(s["all"], cv(s, tol="0.02")["net_tokens"]),
     {Q[0]: 18.7, Q[1]: 9.9, Q[2]: 18.3, R1: 30.7}, 1),
    ("V-E", "CV rule accuracy change at 2 pp (pp)",
     lambda s, E, m: pct(cv(s, tol="0.02")["acc"] - s["all"]["acc_end"]), {R1: -1.7}, 1),
    ("V-B", "GSM8K CV saving at 0.5 pp (%)", lambda s, E, m: saved(s["gsm8k"], cv(s, "gsm8k")["tokens"]),
     {Q[0]: 21, Q[1]: 19, Q[2]: 35}, 0),
    ("V-B", "GSM8K CV accuracy change at 0.5 pp (pp)",
     lambda s, E, m: pct(cv(s, "gsm8k")["acc"] - s["gsm8k"]["acc_end"]), {Q[0]: -1.0, Q[1]: -0.5, Q[2]: -0.8}, 1),
    ("V-B", "GSM8K CV saving at 2 pp (%)", lambda s, E, m: saved(s["gsm8k"], cv(s, "gsm8k", "0.02")["tokens"]),
     {Q[0]: 31, Q[2]: 46}, 0),
    ("V-B", "MATH-500 CV saving at 0.5 pp (%)", lambda s, E, m: saved(s["math500"], cv(s, "math500")["tokens"]),
     {Q[1]: 2, Q[2]: 11}, 0),
    ("V-B", "MATH-500 CV net saving at 0.5 pp is negative",
     lambda s, E, m: float(saved(s["math500"], cv(s, "math500")["net_tokens"]) < 0), {Q[0]: 1, Q[1]: 1, Q[2]: 1}, 0),
    ("V-B", "detector probe-level AUC", lambda s, E, m: E["detector"]["per_model"][m]["probe_auc"],
     {Q[0]: 0.87, Q[1]: 0.86, Q[2]: 0.87}, 2),
    ("V-B", "detector saving at 0.5 pp (%)", lambda s, E, m: pct(E["detector"]["per_model"][m]["0.005"]["saved"]),
     {Q[1]: 3.0, Q[2]: 9.1, R1: 18.1}, 1),
    ("V-B", "detector accuracy change at 0.5 pp (pp)",
     lambda s, E, m: pct(E["detector"]["per_model"][m]["0.005"]["delta_acc"]), {Q[0]: -0.2, Q[1]: -0.5}, 1),
    ("V-B", "detector saving at 2 pp (%)", lambda s, E, m: pct(E["detector"]["per_model"][m]["0.02"]["saved"]),
     {Q[1]: 16, Q[2]: 26}, 0),
    ("V-B", "rule tuned on 0.6B (2 pp), accuracy change (pp)",
     lambda s, E, m: pct(tr(E, "rule", "0.02", Q[0], m)["delta_acc"]), {Q[1]: -3.5, Q[2]: -3.2}, 1),
    ("V-B", "detector trained on 0.6B (2 pp), accuracy change (pp)",
     lambda s, E, m: pct(tr(E, "det", "0.02", Q[0], m)["delta_acc"]), {Q[1]: -3.4}, 1),
    # Probe interval (Table VI and text)
    ("V-B/D", "probe overhead at 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["probe_overhead"]),
     {Q[0]: 2.8}, 1),
    ("V-B", "CV net saving at 0.5 pp, every 512 tokens (%)",
     lambda s, E, m: pct(E["interval"][m]["512"]["cv_net_saved_0.005"]), {Q[0]: 7.0, Q[1]: 2.1, Q[2]: 11.1}, 1),
    ("V-D", "flip rate, probe every 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["flip_rate"]),
     {Q[0]: 3.8}, 1),
    ("V-D", "oracle saving, probe every 512 tokens (%)", lambda s, E, m: pct(E["interval"][m]["512"]["oracle_saved"]),
     {Q[0]: 28, Q[1]: 46, Q[2]: 53}, 0),
    ("V-D", "net saving at 512 exceeds 128, both tolerances",
     lambda s, E, m: float(all(E["interval"][m]["512"][f"cv_net_saved_{t}"] > E["interval"][m]["128"][f"cv_net_saved_{t}"]
                               for t in ("0.005", "0.02"))), {m: 1 for m in ALL}, 0),
    # Commitment test (Table V and text)
    ("V-C", "kept after stabilisation, clean change (%)", lambda s, E, m: pct(iv(s, "kept_after_stabilization")["clean"]),
     {Q[0]: 1.6, Q[1]: 0.7}, 1),
    ("V-C", "kept before stabilisation, clean change (%)",
     lambda s, E, m: pct(iv(s, "kept_before_stabilization")["clean"]), {Q[0]: 17, Q[1]: 2, Q[2]: 0}, 0),
    ("V-C", "mean stabilisation point (% of trace)", lambda s, E, m: pct(s["all"]["mean_stabilization_fraction"]),
     {Q[0]: 54, Q[1]: 39, Q[2]: 32}, 0),
    ("V-C/E", "weighted effect (pp)", lambda s, E, m: pct(iv(s, "weighted")["effect"]),
     {Q[0]: -0.5, Q[1]: 1.8, Q[2]: -0.5, R1: 3.0}, 1),
    ("V-C/E", "weighted effect CI low (pp)", lambda s, E, m: pct(iv(s, "weighted")["ci"][0]),
     {Q[0]: -3.7, Q[1]: -0.3, Q[2]: -2.2, R1: -0.9}, 1),
    ("V-C/E", "weighted effect CI high (pp)", lambda s, E, m: pct(iv(s, "weighted")["ci"][1]),
     {Q[0]: 2.5, Q[1]: 4.2, Q[2]: 1.1, R1: 6.7}, 1),
    ("V-C", "weighted effect without forced rows, |pp| <= 0.3",
     lambda s, E, m: float(abs(pct(iv(s, "weighted_unforced")["effect"])) <= 0.3), {Q[0]: 1, Q[1]: 1, Q[2]: 1}, 0),
    ("V-E", "weighted effect without forced rows (pp)", lambda s, E, m: pct(iv(s, "weighted_unforced")["effect"]),
     {R1: 4.6}, 1),
    ("V-E", "weighted effect without forced rows, CI low", lambda s, E, m: pct(iv(s, "weighted_unforced")["ci"][0]),
     {R1: 1.2}, 1),
    ("V-E", "weighted effect without forced rows, CI high", lambda s, E, m: pct(iv(s, "weighted_unforced")["ci"][1]),
     {R1: 9.3}, 1),
    ("V-C/E", "flip-trace effect (pp)", lambda s, E, m: pct(iv(s, "by_category")["flip"]["effect"]),
     {Q[1]: 13.2, R1: 11.9}, 1),
    ("V-C/E", "flip-trace effect CI low", lambda s, E, m: pct(iv(s, "by_category")["flip"]["ci"][0]),
     {Q[1]: 1.9, R1: 2.4}, 1),
    ("V-C/E", "flip-trace effect CI high", lambda s, E, m: pct(iv(s, "by_category")["flip"]["ci"][1]),
     {Q[1]: 25.0, R1: 21.3}, 1),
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
    ("V-B", "CV rule saving at 0.5 pp, Qwen3 (%)", lambda S, E: [saved(S[m]["all"], cv(S[m])["tokens"]) for m in Q],
     (5, 16), 0),
    ("V-B", "CV rule loss at 0.5 pp, Qwen3 (pp)",
     lambda S, E: [-pct(cv(S[m])["acc"] - S[m]["all"]["acc_end"]) for m in Q], (0.6, 0.9), 1),
    ("V-B", "CV rule saving at 2 pp, Qwen3 (%)",
     lambda S, E: [saved(S[m]["all"], cv(S[m], tol="0.02")["tokens"]) for m in Q], (20, 27), 0),
    ("V-B", "CV rule net saving at 2 pp, Qwen3 (%)",
     lambda S, E: [saved(S[m]["all"], cv(S[m], tol="0.02")["net_tokens"]) for m in Q], (10, 19), 0),
    ("V-B", "GSM8K CV loss at 2 pp, Qwen3 (pp)",
     lambda S, E: [-pct(cv(S[m], "gsm8k", "0.02")["acc"] - S[m]["gsm8k"]["acc_end"]) for m in Q], (2.2, 2.4), 1),
    ("V-B", "detector saving at 0.5 pp, Qwen3 (%)",
     lambda S, E: [pct(E["detector"]["per_model"][m]["0.005"]["saved"]) for m in Q], (3.0, 9.1), 1),
    ("V-B", "detector loss at 0.5 pp, Qwen3 (pp)",
     lambda S, E: [-pct(E["detector"]["per_model"][m]["0.005"]["delta_acc"]) for m in Q], (0.2, 0.5), 1),
    ("V-B", "detector net saving at 0.5 pp < 0, Qwen3",
     lambda S, E: [float(E["detector"]["per_model"][m]["0.005"]["net_saved"] < 0) for m in Q], (1, 1), 0),
    ("V-B", "detector saving at 2 pp, Qwen3 (%)",
     lambda S, E: [pct(E["detector"]["per_model"][m]["0.02"]["saved"]) for m in Q], (16, 26), 0),
    ("V-B", "detector loses less than rule at both tolerances",
     lambda S, E: [float(E["detector"]["per_model"][m][t]["delta_acc"] > cv(S[m], tol=t)["acc"] - S[m]["all"]["acc_end"])
                   for m in Q for t in ("0.005", "0.02")], (1, 1), 0),
    ("V-B", "rules from 1.7B/4B on other Qwen3, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.02", a, b)["delta_acc"]) for a in Q[1:] for b in Q if a != b], (1.5, 2.1), 1),
    ("V-B", "rules from 1.7B/4B on other Qwen3, saving (%)",
     lambda S, E: [pct(tr(E, "rule", "0.02", a, b)["saved"]) for a in Q[1:] for b in Q if a != b], (18, 26), 0),
    ("V-B", "detector from 1.7B/4B on other Qwen3, loss (pp)",
     lambda S, E: [-pct(tr(E, "det", "0.02", a, b)["delta_acc"]) for a in Q[1:] for b in Q if a != b], (0.9, 1.9), 1),
    ("V-E", "R1-tuned rule on Qwen3 at 2 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.02", R1, m)["delta_acc"]) for m in Q], (6.2, 8.9), 1),
    ("V-E", "R1-tuned rule on Qwen3 at 0.5 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "rule", "0.005", R1, m)["delta_acc"]) for m in Q], (5.6, 6.8), 1),
    ("V-E", "R1-trained detector on Qwen3 at 2 pp, loss (pp)",
     lambda S, E: [-pct(tr(E, "det", "0.02", R1, m)["delta_acc"]) for m in Q], (11, 24), 0),
    ("V-E", "Qwen3-tuned rules on R1 at 2 pp, saving (%)",
     lambda S, E: [pct(tr(E, "rule", "0.02", m, R1)["saved"]) for m in Q], (9, 24), 0),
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
