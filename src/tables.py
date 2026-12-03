"""LaTeX tables for the report, from results/summary/summary.json (and intervene summaries).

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
    """+1.2 / $-$1.2 / 0.0 with a true minus sign."""
    if round(x, 1) == 0:
        return "0.0"
    return f"+{x:.1f}" if x > 0 else f"$-${-x:.1f}"


def table_outcomes(S):
    rows = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Model & Data & Acc. & Oracle & Flip & Never & Tokens & Oracle tok. \\", r"\midrule"]
    for m, res in S.items():
        for i, (k, name) in enumerate(DS):
            if k not in res:
                continue
            r = res[k]
            n = r["n_traces"]
            never = r["categories"].get("never", 0) / n
            rows.append(f"{LABEL.get(m, m) if i == 0 else ''} & {name} & {pct(r['acc_end'])} & {pct(r['acc_oracle'])} & "
                        f"{pct(r['flip_rate'])} & {pct(never)} & {r['tokens_end']:.0f} & {r['tokens_oracle']:.0f} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


def table_cv(S):
    """Held-out accuracy and thinking tokens of the CV-selected rule at two accuracy tolerances."""
    rows = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{2}{c}{Full thinking} & \multicolumn{2}{c}{Oracle stop} & \multicolumn{2}{c}{CV rule (acc. / saved)} \\",
            r"Model & Acc. & Tok. & Acc. & Saved & $\le$0.5\,pp & $\le$2\,pp \\", r"\midrule"]
    for m, res in S.items():
        r = res["all"]
        full = r["tokens_end"]
        cv1, cv2 = r["cv"], r.get("cv_by_tolerance", {}).get("0.02", r["cv"])
        rows.append(f"{LABEL.get(m, m)} & {pct(r['acc_end'])} & {full:.0f} & {pct(r['acc_oracle'])} & "
                    f"{pct(1 - r['tokens_oracle'] / full)} & {pct(cv1['acc'])} / {pct(1 - cv1['tokens'] / full)} & "
                    f"{pct(cv2['acc'])} / {pct(1 - cv2['tokens'] / full)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_predictors(S):
    feats = ["conf_at_first_correct", "distinct_answers_so_far", "relative_position",
             "hesitations_per_1k_tokens_so_far", "difficulty_level"]
    names = {"conf_at_first_correct": "Answer confidence", "distinct_answers_so_far": "Distinct answers so far",
             "relative_position": "Relative position", "hesitations_per_1k_tokens_so_far": "Hesitations / 1k tok.",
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
            else:  # report AUC in the direction that separates; a down-arrow means low values predict a flip
                a_ = p["auc_flip_vs_kept"]
                vals.append(f"{a_:.2f}" if a_ >= 0.5 else f"{1 - a_:.2f}\\,$\\downarrow$")
        rows.append(f"{names[f]} & " + " & ".join(vals) + r" \\")
    nflip = " & ".join(str(S[m]["all"]["flip_predictors"]["difficulty_level"]["n_flip"]) for m in ms)
    rows += [r"\midrule", f"\\# flip traces & {nflip} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_commitment(S):
    """Answer changes after continuing from a cut, clean vs with the last number corrupted."""
    rows = [r"\begin{tabular}{llrrrr}", r"\toprule",
            r"Model & Cut & $n$ & Clean & Corrupt & Effect \\", r"\midrule"]
    for m, res in S.items():
        iv = res.get("all", {}).get("intervene") or res.get("intervene")
        if not iv:
            continue
        pos = list(iv["by_position"].items())
        blocks = [(f"{float(p):.0%}".replace("%", r"\%"), d) for p, d in pos]
        if "before_stabilization" in iv:
            blocks += [("before stab.", iv["before_stabilization"]), ("after stab.", iv["after_stabilization"])]
        if "all" in iv and "paired_effect" in iv:
            blocks.append(("all cuts", dict(iv["all"], effect=iv["paired_effect"]["effect"])))
        for i, (name, d) in enumerate(blocks):
            rows.append(f"{LABEL.get(m, m) if i == 0 else ''} & {name} & {d['corrupt']['n']} & "
                        f"{pct(d['clean']['changed'])} & {pct(d['corrupt']['changed'])} & {signed(100 * d['effect'])} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


def table_detector(E):
    """Learned stabilisation detector vs the CV-selected rule, both under grouped 5-fold CV."""
    D = E["detector"]["per_model"]
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r" & & \multicolumn{2}{c}{$\le$0.5\,pp} & \multicolumn{2}{c}{$\le$2\,pp} \\",
            r"Model & AUC & Rules & Detector & Rules & Detector \\", r"\midrule"]
    for m, d in D.items():
        cells = []
        for tol in ("0.005", "0.02"):
            x = d[tol]
            cells += [f"{signed(100 * x['rule_delta_acc'])} / {pct(x['rule_saved'])}",
                      f"{signed(100 * x['det_delta_acc'])} / {pct(x['det_saved'])}"]
        rows.append(f"{LABEL.get(m, m)} & {d['probe_auc']:.2f} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def table_interval(E):
    """Oracle and CV-rule results when probing every 128, 256 or 512 tokens."""
    I = E["interval"]
    rows = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Model & Interval & Oracle acc. & Oracle saved & Flip & CV saved ($\le$2\,pp) \\", r"\midrule"]
    for m, d in I.items():
        for i, (k, x) in enumerate(d.items()):
            rows.append(f"{LABEL.get(m, m) if i == 0 else ''} & {k} & {pct(x['acc_oracle'])} & {pct(x['oracle_saved'])} & "
                        f"{pct(x['flip_rate'])} & {pct(x['cv_saved_0.02'])} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.summary))
    for name, fn in [("outcomes", table_outcomes), ("cv", table_cv), ("predictors", table_predictors),
                     ("commitment", table_commitment)]:
        with open(os.path.join(a.out, f"{name}.tex"), "w") as f:
            f.write(fn(S) + "\n")
    ep = os.path.join(os.path.dirname(a.summary), "extra.json")
    if os.path.exists(ep):
        E = json.load(open(ep))
        for name, fn in [("detector", table_detector), ("interval", table_interval)]:
            with open(os.path.join(a.out, f"{name}.tex"), "w") as f:
                f.write(fn(E) + "\n")
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
