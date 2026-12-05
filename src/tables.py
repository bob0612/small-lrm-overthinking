"""LaTeX tables for the report, from results/summary/summary.json and results/summary/extra.json.

Usage: python -m src.tables results/summary/summary.json --out report/tables
"""
from __future__ import annotations

import argparse
import json
import os

LABEL = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "r1-distill-1.5b": "R1-Distill"}
DS = [("gsm8k", "GSM8K"), ("math500", "MATH-500"), ("aime", "AIME"), ("all", "All")]


def pct(x):
    return f"{100 * x:.1f}".replace("-0.0", "0.0")


def signed(x):
    """+1.2 / $-$1.2 / 0.0 with a true minus sign (x already in points or percent)."""
    if round(x, 1) == 0:
        return "0.0"
    return f"+{x:.1f}" if x > 0 else f"$-${-x:.1f}"


def thousands(x):
    return f"{x:,.0f}".replace(",", "{,}")


def finish(rows):
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


def table_outcomes(S):
    rows = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
            r"Model & Data & Acc. & Oracle & Flip & Nat. & Never & Tokens & Oracle tok. \\", r"\midrule"]
    for m, res in S.items():
        for i, (k, name) in enumerate(DS):
            if k not in res:
                continue
            r = res[k]
            never = r["categories"].get("never", 0) / r["n_traces"]
            rows.append(f"{LABEL.get(m, m) if i == 0 else ''} & {name} & {pct(r['acc_end'])} & {pct(r['acc_oracle'])} & "
                        f"{pct(r['flip_rate'])} & {pct(r['flip_rate_natural'])} & {pct(never)} & {thousands(r['tokens_end'])} & "
                        f"{thousands(r['tokens_oracle'])} \\\\")
        rows.append(r"\midrule")
    return finish(rows)


def table_predictors(S):
    feats = ["conf_at_first_correct", "tokens_so_far", "distinct_answers_so_far",
             "hesitations_per_1k_tokens_so_far", "difficulty_level"]
    names = {"conf_at_first_correct": "Answer confidence $c_j$", "tokens_so_far": "Thinking tokens so far $t_j$",
             "distinct_answers_so_far": "Distinct answers so far", "hesitations_per_1k_tokens_so_far": "Hesitations / 1k tok.",
             "difficulty_level": "Difficulty level"}
    ms = list(S)
    rows = [r"\begin{tabular}{l" + "r" * len(ms) + "}", r"\toprule",
            "Signal at first correct probe & " + " & ".join(LABEL.get(m, m) for m in ms) + r" \\", r"\midrule"]
    for f in feats:
        vals = []
        for m in ms:
            p = S[m]["all"]["flip_predictors"].get(f)
            if p is None:
                vals.append("--")
            else:  # AUC in the direction that separates; a down-arrow means low values predict a flip
                a_ = p["auc_flip_vs_kept"]
                vals.append(f"{a_:.2f}" if a_ >= 0.5 else f"{1 - a_:.2f}\\,$\\downarrow$")
        rows.append(f"{names[f]} & " + " & ".join(vals) + r" \\")
    fp = [S[m]["all"]["flip_predictors"]["difficulty_level"] for m in ms]
    rows += [r"\midrule", "Flip / kept traces & " + " & ".join(f"{p['n_flip']} / {thousands(p['n_kept'])}" for p in fp)
             + r" \\", r"\midrule"]
    return finish(rows)


def table_stopping(S, E):
    """Oracle, CV-selected rule and learned detector on held-out folds, at both tolerances: change in accuracy (points),
    thinking tokens saved and tokens saved net of probing (%)."""
    rows = [r"\begin{tabular}{lrrrrrrrrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Oracle} & \multicolumn{6}{c}{Tolerance 0.5 points} & \multicolumn{6}{c}{Tolerance 2 points} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-9}\cmidrule(lr){10-15}",
            r" & & & \multicolumn{3}{c}{Rule} & \multicolumn{3}{c}{Detector} & \multicolumn{3}{c}{Rule} & \multicolumn{3}{c}{Detector} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(lr){13-15}",
            r"Model & $\Delta$Acc. & Saved & $\Delta$Acc. & Saved & Net & $\Delta$Acc. & Saved & Net & $\Delta$Acc. & Saved & Net & $\Delta$Acc. & Saved & Net \\",
            r"\midrule"]
    rows[0] = r"\begin{tabular}{l" + "r" * 14 + "}"
    for m, res in S.items():
        r = res["all"]
        full, b_acc = r["tokens_end"], r["acc_end"]
        cells = [signed(100 * (r["acc_oracle"] - b_acc)), pct(1 - r["tokens_oracle"] / full)]
        for tol in ("0.005", "0.02"):
            cv = r["cv"] if tol == "0.005" else r["cv_by_tolerance"][tol]
            cells += [signed(100 * cv["delta_acc"]), pct(1 - cv["tokens"] / full), signed(100 * (1 - cv["net_tokens"] / full))]
            d = E["detector"]["per_model"][m][tol] if E else None
            cells += [signed(100 * d["delta_acc"]), pct(d["saved"]), signed(100 * d["net_saved"])] if d else ["--"] * 3
        rows.append(f"{LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    return finish(rows)


def table_commitment(S):
    """Commitment test: share of continuations whose final answer differs from the original one (%), clean and with
    the last number corrupted; effect = corrupt minus clean with a 95% trace-level bootstrap CI."""
    rows = [r"\begin{tabular}{llrrrrr}", r"\toprule",
            r"Model & Subset & Pairs & Clean & Corrupt & Effect [95\% CI] & Forced \\", r"\midrule"]
    for m, res in S.items():
        iv = res.get("intervene")
        if not iv:
            continue
        blocks = [("kept, before stab.", iv.get("kept_before_stabilization")),
                  ("kept, after stab.", iv.get("kept_after_stabilization"))]
        blocks += [(c, iv["by_category"][c]) for c in ("flip", "late") if c in iv["by_category"]]
        blocks += [("all, weighted", iv["weighted"])]
        first = True
        for name, d in blocks:
            if not d:
                continue
            ci = d["ci"]
            rows.append(f"{LABEL.get(m, m) if first else ''} & {name} & {d['n_pairs']} & {pct(d['clean'])} & "
                        f"{pct(d['corrupt'])} & {signed(100 * d['effect'])} [{signed(100 * ci[0])}, {signed(100 * ci[1])}] & "
                        f"{pct(d['forced_clean'])} / {pct(d['forced_corrupt'])} \\\\")
            first = False
        rows.append(r"\midrule")
    return finish(rows)


def table_interval(E):
    """Probing every 128, 256 or 512 tokens: oracle saving, flip rate, probe overhead, and the CV rule's thinking-token
    and net savings (%)."""
    I = E["interval"]
    rows = [r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
            r" & & & & & \multicolumn{3}{c}{Tolerance 0.5 points} & \multicolumn{3}{c}{Tolerance 2 points} \\",
            r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
            r"Model & Interval & Oracle & Flip & Overhead & $\Delta$Acc. & Saved & Net & $\Delta$Acc. & Saved & Net \\",
            r"\midrule"]
    for m, d in I.items():
        for i, (k, x) in enumerate(d.items()):
            rows.append(f"{LABEL.get(m, m) if i == 0 else ''} & {k} & {pct(x['oracle_saved'])} & {pct(x['flip_rate'])} & "
                        f"{pct(x['probe_overhead'])} & {signed(100 * x['cv_delta_acc_0.005'])} & {pct(x['cv_saved_0.005'])} & "
                        f"{signed(100 * x['cv_net_saved_0.005'])} & {signed(100 * x['cv_delta_acc_0.02'])} & "
                        f"{pct(x['cv_saved_0.02'])} & {signed(100 * x['cv_net_saved_0.02'])} \\\\")
        rows.append(r"\midrule")
    return finish(rows)


def table_transfer(E, tol="0.02"):
    """Thresholds selected on one model (rows) and applied to another (columns) on held-out problems: change in
    accuracy (points) / thinking tokens saved (%)."""
    ms = list(E["interval"])
    rows = [r"\begin{tabular}{ll" + "r" * len(ms) + "}", r"\toprule",
            r"& Tuned on & " + " & ".join(LABEL.get(m, m) for m in ms) + r" \\", r"\midrule"]
    for kind, T in (("Rule", E["transfer"][tol]), ("Detector", E["detector"]["transfer"][tol])):
        for i, src in enumerate(ms):
            cells = [f"{signed(100 * T[f'{src}->{dst}']['delta_acc'])} / {signed(100 * T[f'{src}->{dst}']['net_saved'])}" for dst in ms]
            rows.append(f"{kind if i == 0 else ''} & {LABEL.get(src, src)} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    return finish(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.summary))
    ep = os.path.join(os.path.dirname(a.summary), "extra.json")
    E = json.load(open(ep)) if os.path.exists(ep) else None
    tabs = [("outcomes", lambda: table_outcomes(S)), ("predictors", lambda: table_predictors(S)),
            ("commitment", lambda: table_commitment(S))]
    if E and "detector" in E:
        tabs += [("stopping", lambda: table_stopping(S, E)), ("interval", lambda: table_interval(E)),
                 ("transfer", lambda: table_transfer(E))]
    for name, fn in tabs:
        with open(os.path.join(a.out, f"{name}.tex"), "w") as f:
            f.write(fn() + "\n")
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
