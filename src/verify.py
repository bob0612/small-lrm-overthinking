"""Check every headline number in the report against a summary.json produced by src.analysis.

Usage:  python -m src.verify results/summary/summary.json
Prints one line per claim (paper value, recomputed value) and exits with status 1 if any claim does not match
after rounding to the precision the paper prints.
"""
from __future__ import annotations

import json
import os
import sys

M = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"]


def pct(x):
    return 100 * x


def saved(d, tok):
    return 100 * (1 - tok / d["tokens_end"])


# (section, description, function of the per-model summary -> value, paper values for 0.6B/1.7B/4B, decimals)
CLAIMS = [
    ("Tab. I", "accuracy of full thinking (%)", lambda s: pct(s["all"]["acc_end"]), [71.6, 86.4, 92.0], 1),
    ("Tab. I", "oracle accuracy (%)", lambda s: pct(s["all"]["acc_oracle"]), [77.3, 89.0, 93.7], 1),
    ("Tab. I", "never-correct traces (%)", lambda s: pct(s["all"]["categories"]["never"] / s["all"]["n_traces"]),
     [22.7, 11.0, 6.3], 1),
    ("Tab. I", "mean thinking tokens", lambda s: s["all"]["tokens_end"], [3009, 3190, 3138], 0),
    ("V-A", "flip rate (%)", lambda s: pct(s["all"]["flip_rate"]), [5.7, 2.6, 1.7], 1),
    ("V-A", "flip rate CI low (%)", lambda s: pct(s["all"]["flip_rate_ci"][0]), [4.7, 1.9, 1.1], 1),
    ("V-A", "flip rate CI high (%)", lambda s: pct(s["all"]["flip_rate_ci"][1]), [6.8, 3.4, 2.4], 1),
    ("V-A", "flips among ever-correct traces (%)", lambda s: pct(s["all"]["flip_share_of_ever_correct"]),
     [7.4, 2.9, 1.8], 1),
    ("V-A", "thinking after first correct probe (%)",
     lambda s: pct(s["all"]["mean_wasted_fraction_after_first_correct"]), [57, 70, 75], 0),
    ("V-A", "oracle token saving (%)", lambda s: saved(s["all"], s["all"]["tokens_oracle"]), [36, 54, 62], 0),
    ("V-A", "forced-answer accuracy at half the trace (%)", lambda s: pct(s["all"]["trajectory"][10]),
     [42, 73, 81], 0),
    ("V-A", "MATH-500 level-5 flip rate (%)", lambda s: pct(s["math500-L5"]["flip_rate"]), [11.6, 2.2, 2.6], 1),
    ("V-A", "GSM8K flip rate (%)", lambda s: pct(s["gsm8k"]["flip_rate"]), [4.3, 2.9, 1.9], 1),
    ("V-A", "mean answer confidence of flips at first correct", lambda s:
     s["all"]["flip_predictors"]["conf_at_first_correct"]["mean_flip"], [0.45, 0.59, 0.62], 2),
    ("Tab. II", "AUC, answer confidence (oriented)", lambda s:
     1 - s["all"]["flip_predictors"]["conf_at_first_correct"]["auc_flip_vs_kept"], [0.75, 0.64, 0.58], 2),
    ("Tab. II", "AUC, relative position (oriented)", lambda s:
     1 - s["all"]["flip_predictors"]["relative_position"]["auc_flip_vs_kept"], [0.71, 0.64, 0.63], 2),
    ("Tab. III", "CV rule saving at 0.5 pp (%)", lambda s: saved(s["all"], s["all"]["cv"]["tokens"]),
     [2.1, 0.0, 4.7], 1),
    ("Tab. III", "CV rule accuracy at 0.5 pp (%)", lambda s: pct(s["all"]["cv"]["acc"]), [71.3, 86.4, 91.6], 1),
    ("Tab. III", "CV rule saving at 2 pp (%)",
     lambda s: saved(s["all"], s["all"]["cv_by_tolerance"]["0.02"]["tokens"]), [27.5, 11.7, 21.8], 1),
    ("Tab. III", "CV rule accuracy at 2 pp (%)", lambda s: pct(s["all"]["cv_by_tolerance"]["0.02"]["acc"]),
     [69.9, 84.8, 90.2], 1),
    ("V-B", "GSM8K CV saving at 0.5 pp (%)", lambda s: saved(s["gsm8k"], s["gsm8k"]["cv"]["tokens"]),
     [17, 14, 23], 0),
    ("V-B", "GSM8K CV saving at 2 pp (%)",
     lambda s: saved(s["gsm8k"], s["gsm8k"]["cv_by_tolerance"]["0.02"]["tokens"]), [28, 31, 47], 0),
    ("V-C", "answer changed after stabilisation, clean (%)",
     lambda s: pct(s["intervene"]["after_stabilization"]["clean"]["changed"]), [6.8, 2.5, 0.6], 1),
    ("V-C", "answer changed before stabilisation, clean (%)",
     lambda s: pct(s["intervene"]["before_stabilization"]["clean"]["changed"]), [28.3, 15.8, 8.8], 1),
    ("V-C", "mean stabilisation point (% of trace)", lambda s: pct(s["all"]["mean_stabilization_fraction"]),
     [56, 43, 37], 0),
    ("V-C", "paired effect, corrupt minus clean (pp)", lambda s: pct(s["intervene"]["paired_effect"]["effect"]),
     [-0.5, 4.2, 0.0], 1),
    ("V-C", "paired effect CI low (pp)", lambda s: pct(s["intervene"]["paired_effect"]["ci"][0]),
     [-4.3, 0.7, -2.8], 1),
    ("V-C", "paired effect CI high (pp)", lambda s: pct(s["intervene"]["paired_effect"]["ci"][1]),
     [3.8, 8.0, 2.8], 1),
    ("V-C", "accuracy drop after corruption (pp)", lambda s: pct(s["intervene"]["all"]["accuracy_drop"]),
     [3.1, 0.3, 0.8], 1),
    ("VI-C", "probe noise at end of thinking (%)", lambda s: pct(s["all"]["probe_noise_at_end"]), [4.2, 1.1, 0.5], 1),
]


# Claims from results/summary/extra.json (src.extra): same layout, function of (extra, model).
EXTRA_CLAIMS = [
    ("Tab. IV", "detector probe-level AUC", lambda E, m: E["detector"]["per_model"][m]["probe_auc"], [0.87, 0.86, 0.87], 2),
    ("Tab. IV", "detector saving at 0.5 pp (%)", lambda E, m: pct(E["detector"]["per_model"][m]["0.005"]["det_saved"]),
     [3.8, 3.0, 8.9], 1),
    ("Tab. IV", "detector saving at 2 pp (%)", lambda E, m: pct(E["detector"]["per_model"][m]["0.02"]["det_saved"]),
     [17.9, 16.5, 23.7], 1),
    ("Tab. IV", "detector accuracy change at 2 pp (pp)",
     lambda E, m: pct(E["detector"]["per_model"][m]["0.02"]["det_delta_acc"]), [-1.6, -1.6, -1.0], 1),
    ("V-B", "rule tuned on 4B, accuracy change (pp)",
     lambda E, m: pct(E["transfer"]["0.02"][f"qwen3-4b->{m}"]["delta_acc"]), [-2.1, -2.1, -1.8], 1),
    ("V-B", "rule tuned on 4B, saving (%)", lambda E, m: pct(E["transfer"]["0.02"][f"qwen3-4b->{m}"]["saved"]),
     [23, 17, 23], 0),
    ("V-B", "detector trained on 4B, accuracy change (pp)",
     lambda E, m: pct(E["detector"]["transfer"]["0.02"][f"qwen3-4b->{m}"]["delta_acc"]), [-1.4, -1.6, -1.0], 1),
    ("V-B", "detector trained on 4B, saving (%)",
     lambda E, m: pct(E["detector"]["transfer"]["0.02"][f"qwen3-4b->{m}"]["saved"]), [21, 20, 24], 0),
    ("V-B", "budget tuned on 0.6B, accuracy change (pp)",
     lambda E, m: pct(E["transfer"]["0.02"][f"qwen3-0.6b->{m}"]["delta_acc"]), [-1.7, -3.5, -3.2], 1),
    ("Tab. VI", "flip rate, probe every 512 tokens (%)", lambda E, m: pct(E["interval"][m]["512"]["flip_rate"]),
     [3.8, 2.1, 1.1], 1),
    ("Tab. VI", "oracle saving, probe every 512 tokens (%)",
     lambda E, m: pct(E["interval"][m]["512"]["oracle_saved"]), [28, 46, 53], 0),
    ("Tab. VI", "CV saving at 2 pp, every 512 tokens (%)",
     lambda E, m: pct(E["interval"][m]["512"]["cv_saved_0.02"]), [25.2, 16.3, 24.0], 1),
]


R1 = "r1-distill-1.5b"
# Claims about the second training recipe (R1-Distill): (where, description, function of (summary, extra), paper value, decimals)
R1_CLAIMS = [
    ("V-E", "R1-Distill accuracy (%)", lambda S, E: pct(S[R1]["all"]["acc_end"]), 81.5, 1),
    ("V-E", "R1-Distill flip rate (%)", lambda S, E: pct(S[R1]["all"]["flip_rate"]), 5.0, 1),
    ("V-E", "R1-Distill flip rate CI low (%)", lambda S, E: pct(S[R1]["all"]["flip_rate_ci"][0]), 4.1, 1),
    ("V-E", "R1-Distill flip rate CI high (%)", lambda S, E: pct(S[R1]["all"]["flip_rate_ci"][1]), 6.1, 1),
    ("V-E", "R1-Distill thinking after first correct (%)",
     lambda S, E: pct(S[R1]["all"]["mean_wasted_fraction_after_first_correct"]), 66, 0),
    ("V-E", "R1-Distill oracle saving (%)", lambda S, E: saved(S[R1]["all"], S[R1]["all"]["tokens_oracle"]), 51, 0),
    ("V-E", "R1-Distill AUC confidence (oriented)",
     lambda S, E: 1 - S[R1]["all"]["flip_predictors"]["conf_at_first_correct"]["auc_flip_vs_kept"], 0.68, 2),
    ("V-E", "R1-Distill AUC position (oriented)",
     lambda S, E: 1 - S[R1]["all"]["flip_predictors"]["relative_position"]["auc_flip_vs_kept"], 0.72, 2),
    ("V-E", "R1-Distill CV saving at 0.5 pp (%)", lambda S, E: saved(S[R1]["all"], S[R1]["all"]["cv"]["tokens"]), 27.8, 1),
    ("V-E", "R1-Distill CV saving at 2 pp (%)",
     lambda S, E: saved(S[R1]["all"], S[R1]["all"]["cv_by_tolerance"]["0.02"]["tokens"]), 35.6, 1),
    ("V-E", "rule fires early on R1-Distill (%)", lambda S, E: pct(E["precision"][R1]["fires_early"]), 54, 0),
    ("V-E", "rule fires early, Qwen3 min (%)",
     lambda S, E: pct(min(E["precision"][m]["fires_early"] for m in M)), 62, 0),
    ("V-E", "rule fires early, Qwen3 max (%)",
     lambda S, E: pct(max(E["precision"][m]["fires_early"] for m in M)), 84, 0),
    ("V-E", "stop answer is final, R1-Distill (%)", lambda S, E: pct(E["precision"][R1]["stop_equals_final"]), 93, 0),
    ("V-E", "stop answer is final, Qwen3 min (%)",
     lambda S, E: pct(min(E["precision"][m]["stop_equals_final"] for m in M)), 81, 0),
    ("V-E", "stop answer is final, Qwen3 max (%)",
     lambda S, E: pct(max(E["precision"][m]["stop_equals_final"] for m in M)), 89, 0),
    ("V-E", "R1-Distill detector saving at 0.5 pp (%)",
     lambda S, E: pct(E["detector"]["per_model"][R1]["0.005"]["det_saved"]), 19.1, 1),
    ("V-E", "R1-tuned rule on Qwen3, worst loss (pp)",
     lambda S, E: pct(min(E["transfer"]["0.005"][f"{R1}->{m}"]["delta_acc"] for m in M)), -7.4, 1),
    ("V-E", "R1-tuned rule on Qwen3, smallest loss (pp)",
     lambda S, E: pct(max(E["transfer"]["0.005"][f"{R1}->{m}"]["delta_acc"] for m in M)), -5.5, 1),
    ("V-E", "Qwen3-tuned rules (1.7B/4B) on R1, min saving (%)",
     lambda S, E: pct(min(E["transfer"]["0.02"][f"{m}->{R1}"]["saved"] for m in M[1:])), 4, 0),
    ("V-E", "Qwen3-tuned rules (1.7B/4B) on R1, max saving (%)",
     lambda S, E: pct(max(E["transfer"]["0.02"][f"{m}->{R1}"]["saved"] for m in M[1:])), 7, 0),
    ("V-E", "Qwen3-tuned rules on R1 at 0.5 pp, max saving (%)",
     lambda S, E: pct(max(E["transfer"]["0.005"][f"{m}->{R1}"]["saved"] for m in M)), 0, 0),
    ("V-E", "0.6B-tuned budget on R1 at 2 pp, saving (%)",
     lambda S, E: pct(E["transfer"]["0.02"][f"qwen3-0.6b->{R1}"]["saved"]), 24, 0),
    ("V-E", "0.6B-tuned budget on R1 at 2 pp, accuracy change (pp)",
     lambda S, E: pct(E["transfer"]["0.02"][f"qwen3-0.6b->{R1}"]["delta_acc"]), -1.2, 1),
    ("V-E", "R1-Distill changed after stabilisation, clean (%)",
     lambda S, E: pct(S[R1]["intervene"]["after_stabilization"]["clean"]["changed"]), 1.2, 1),
    ("V-E", "R1-Distill changed before stabilisation, clean (%)",
     lambda S, E: pct(S[R1]["intervene"]["before_stabilization"]["clean"]["changed"]), 25.8, 1),
    ("V-E", "R1-Distill paired effect (pp)", lambda S, E: pct(S[R1]["intervene"]["paired_effect"]["effect"]), 6.2, 1),
    ("V-E", "R1-Distill paired effect CI low", lambda S, E: pct(S[R1]["intervene"]["paired_effect"]["ci"][0]), 2.2, 1),
    ("V-E", "R1-Distill paired effect CI high", lambda S, E: pct(S[R1]["intervene"]["paired_effect"]["ci"][1]), 10.4, 1),
    ("V-E", "R1-Distill accuracy drop after corruption (pp)",
     lambda S, E: pct(S[R1]["intervene"]["all"]["accuracy_drop"]), 0.8, 1),
    ("V-E", "R1-Distill forced continuations, min (%)",
     lambda S, E: pct(S[R1]["intervene"]["all"]["forced_range"][0]), 13, 0),
    ("V-E", "R1-Distill forced continuations, max (%)",
     lambda S, E: pct(S[R1]["intervene"]["all"]["forced_range"][1]), 33, 0),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/summary/summary.json"
    S = json.load(open(path))
    bad = 0
    print(f"{'where':8} {'claim':50} {'model':11} {'paper':>8} {'recomputed':>11}")
    for where, desc, fn, paper, dec in CLAIMS:
        for m, want in zip(M, paper):
            got = round(fn(S[m]), dec) + 0.0
            ok = abs(got - want) < 10 ** (-dec) / 2 + 1e-9
            bad += not ok
            print(f"{where:8} {desc:50} {m:11} {want:8.{dec}f} {got:11.{dec}f}  {'ok' if ok else 'MISMATCH'}")
    n = len(CLAIMS) * len(M)
    ep = os.path.join(os.path.dirname(path), "extra.json")
    if os.path.exists(ep):
        E = json.load(open(ep))
        for where, desc, fn, paper, dec in EXTRA_CLAIMS:
            for m, want in zip(M, paper):
                got = round(fn(E, m), dec) + 0.0
                ok = abs(got - want) < 10 ** (-dec) / 2 + 1e-9
                bad += not ok
                n += 1
                print(f"{where:8} {desc:50} {m:11} {want:8.{dec}f} {got:11.{dec}f}  {'ok' if ok else 'MISMATCH'}")
        if R1 in S and R1 in E.get("precision", {}):
            for where, desc, fn, want, dec in R1_CLAIMS:
                got = round(fn(S, E), dec) + 0.0
                ok = abs(got - want) < 10 ** (-dec) / 2 + 1e-9
                bad += not ok
                n += 1
                print(f"{where:8} {desc:50} {R1:11} {want:8.{dec}f} {got:11.{dec}f}  {'ok' if ok else 'MISMATCH'}")
    print(f"\n{n - bad}/{n} claims match the report.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
