"""Figures for the report, from results/summary/summary.json.

Usage: python -m src.figures results/summary/summary.json --out report/figures
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Match the paper's Times body text.
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
# No creation date in the PDFs, so rebuilt figures are byte-identical to the committed ones.
SAVE = dict(metadata={"CreationDate": None, "ModDate": None})

COLORS = {"qwen3-0.6b": "#4C72B0", "qwen3-1.7b": "#DD8452", "qwen3-4b": "#55A868", "r1-distill-1.5b": "#8172B3"}
LABEL = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "r1-distill-1.5b": "R1-Distill-1.5B"}
RULE_NAME = {"fixed": "Fixed budget", "consistency": "Consistency", "confidence": "Confidence", "cons+conf": "Consistency + confidence"}
RULE_MARK = {"fixed": "s", "consistency": "o", "confidence": "^", "cons+conf": "D"}


def pareto(points):
    """Upper-left frontier of (tokens, acc) points."""
    pts = sorted(points)
    out, best = [], -1
    for t, a in pts:
        if a > best:
            out.append((t, a))
            best = a
    return out


def fig_trajectory(S, split, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m, res in S.items():
        tr = res[split]["trajectory"]
        # Bin 0 is before any probe exists, so it is left out rather than drawn as 0% accuracy.
        xs = [i / (len(tr) - 1) for i in range(1, len(tr))]
        ax.plot(xs, [100 * v for v in tr[1:]], color=COLORS.get(m), label=LABEL.get(m, m), lw=1.6, marker="o", ms=2)
        ax.axhline(100 * res[split]["acc_oracle"], color=COLORS.get(m), ls=":", lw=1)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Fraction of thinking completed")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, **SAVE)
    plt.close(fig)


def fig_pareto(S, split, path):
    models = list(S)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.6))
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        r = S[m][split]
        base_t, base_a = r["tokens_end"], 100 * r["acc_end"]
        for kind, mk in RULE_MARK.items():
            pts = [(x["tokens"] / base_t, 100 * x["acc"]) for x in r["rules"] if x["rule"] == kind]
            fr = pareto(pts)
            ax.plot([p[0] for p in fr], [p[1] for p in fr], marker=mk, ms=3, lw=1, label=RULE_NAME[kind])
        ax.scatter([r["tokens_oracle"] / base_t], [100 * r["acc_oracle"]], color="r", marker="*", s=50, zorder=5,
                   label="Oracle stop")
        for tol, mk, lab in (("0.005", "X", r"CV rule ($\leq$0.5 pt)"), ("0.02", "P", r"CV rule ($\leq$2 pt)")):
            cv = r["cv"] if tol == "0.005" else r["cv_by_tolerance"][tol]
            ax.scatter([cv["tokens"] / base_t], [100 * cv["acc"]], facecolor="none", edgecolor="purple", marker=mk,
                       s=42, lw=1.0, zorder=6, label=lab)
        ax.scatter([1.0], [base_a], color="k", zorder=7, s=14, label="Full thinking")
        lo = min(min(p[1] for x in RULE_MARK for p in pareto([(y["tokens"] / base_t, 100 * y["acc"])
                                                                  for y in r["rules"] if y["rule"] == x])), base_a)
        ax.set_ylim(max(lo - 2, 0), 100 * r["acc_oracle"] + 3)
        ax.set_title(LABEL.get(m, m), fontsize=8)
        ax.set_xlabel("Thinking tokens (relative to full)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=4, loc="upper center", fontsize=7, handletextpad=0.3,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(path, **SAVE)
    plt.close(fig)


def wilson(p, n, z=1.96):
    """95% Wilson interval for a proportion p observed on n items."""
    if n <= 0:
        return 0.0, 0.0
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(c - h, 0.0), min(c + h, 1.0)


def fig_flip_by_level(S, path):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    w = 0.8 / max(len(S), 1)
    for i, (m, res) in enumerate(S.items()):
        d = [res.get(f"math500-L{lv}", {}) for lv in range(1, 6)]
        ys = [100 * x.get("flip_rate_natural", 0) for x in d]  # traces that end their thinking naturally
        # 95% bootstrap interval over problems (both samples of a problem resampled together); Wilson as fallback
        ci = [tuple(x["flip_rate_natural_ci"]) if "flip_rate_natural_ci" in x else wilson(x.get("flip_rate", 0), x.get("n_traces", 1))
              for x in d]
        xs = [lv + (i - (len(S) - 1) / 2) * w for lv in range(1, 6)]
        ax.bar(xs, ys, width=w, color=COLORS.get(m), label=LABEL.get(m, m))
        ax.errorbar(xs, ys, yerr=[[y - 100 * a for y, (a, _) in zip(ys, ci)], [100 * b - y for y, (_, b) in zip(ys, ci)]],
                    fmt="none", ecolor="0.3", elinewidth=0.6, capsize=1.2)
    ax.set_xlabel("MATH-500 difficulty level")
    ax.set_xticks(range(1, 6))
    ax.set_ylabel("Flip rate (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, **SAVE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.summary))
    fig_trajectory(S, "all", os.path.join(a.out, "trajectory.pdf"))
    fig_pareto(S, "all", os.path.join(a.out, "pareto.pdf"))
    ex = os.path.join(os.path.dirname(os.path.dirname(a.summary)), "qwen3-1.7b", "traces_probes.jsonl")
    if os.path.exists(ex):  # worked example for the overview figure: grade only this one trace
        from src.analysis import GRADE

        for line in open(ex):
            r = json.loads(line)
            if r["id"] == "gsm8k-837" and r["sample"] == 1:
                for p in r["probes"]:
                    p["ok"] = GRADE(p["ans"], r["gold"])
                fig_mechanism(r, os.path.join(a.out, "mechanism.pdf"))
                break
    ep = os.path.join(os.path.dirname(a.summary), "extra.json")
    if os.path.exists(ep) and "curve" in json.load(open(ep)):
        fig_matched(json.load(open(ep)), os.path.join(a.out, "matched.pdf"))
    if any("math500-L1" in r for r in S.values()):
        fig_flip_by_level(S, os.path.join(a.out, "flip_by_level.pdf"))
    print("figures written to", a.out)



def fig_matched(E, path):
    """Held-out accuracy loss against net tokens saved, CV rule vs learned detector, one point per tolerance."""
    C = E["curve"]
    fig, axes = plt.subplots(1, len(C), figsize=(7.0, 1.75), sharex=True)
    for ax, (m, d) in zip(axes, C.items()):
        for kind, col, mk in (("rule", "#4C72B0", "o"), ("detector", "#C44E52", "s")):
            pts = sorted([(0.0, 0.0)] + [(-100 * v["delta_acc"], 100 * v["net_saved"]) for v in d[kind].values()])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ms=3, lw=1,
                    label="CV rule" if kind == "rule" else "Detector")
        ax.set_title(LABEL.get(m, m), fontsize=8)
        ax.set_xlabel("Held-out loss (points)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Net saved (%)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, **SAVE)
    plt.close(fig)


def fig_mechanism(trace, path):
    """(a) How a trace is probed; (b) the answer trajectory of one real correct-then-wrong trace."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    green, red, grey, blue = "#2E8B57", "#C0392B", "#7F8C8D", "#2C5D8F"
    fig = plt.figure(figsize=(7.16, 2.35))
    axa = fig.add_axes([0.005, 0.02, 0.43, 0.9])
    axb = fig.add_axes([0.535, 0.17, 0.455, 0.66])

    # (a) schematic -------------------------------------------------------------------------
    axa.set_xlim(0, 10)
    axa.set_ylim(0, 6)
    axa.axis("off")
    fig.text(0.01, 0.95, "(a) Probing a thinking trace", fontsize=8.5, weight="bold")
    box = dict(boxstyle="round,pad=0.02,rounding_size=0.12", lw=0.8)
    axa.add_patch(FancyBboxPatch((0.2, 3.9), 1.5, 0.9, fc="#ECF0F1", ec=grey, **box))
    axa.text(0.95, 4.35, "problem $x$", ha="center", va="center", fontsize=7.5)
    axa.add_patch(FancyBboxPatch((1.85, 3.9), 6.9, 0.9, fc="#EAF2FB", ec=blue, **box))
    axa.text(5.3, 4.35, r"thinking $z_1 \dots z_L$ (sampled once)", ha="center", va="center", fontsize=7.5,
             bbox=dict(fc="#EAF2FB", ec="none", pad=0.5))
    axa.add_patch(FancyBboxPatch((8.9, 3.9), 0.95, 0.9, fc="#ECF0F1", ec=grey, **box))
    axa.text(9.37, 4.35, "answer", ha="center", va="center", fontsize=7)
    cuts = [3.0, 4.7, 6.4, 8.75]
    labels = ["$t_1$", "$t_2$", r"$t_3$", "$t_m{=}L$"]
    for c, lab in zip(cuts, labels):  # cut marks on the box edges only, so the box label stays readable
        axa.plot([c, c], [4.6, 4.95], color=blue, lw=1.2)
        axa.plot([c, c], [3.75, 4.1], color=blue, lw=1.2)
        axa.text(c, 5.05, lab, ha="center", va="bottom", fontsize=7.5)
        axa.add_patch(FancyArrowPatch((c, 3.8), (c, 2.75), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=grey))
    axa.add_patch(FancyBboxPatch((1.95, 1.65), 7.6, 1.0, fc="white", ec=grey, **box))
    axa.text(5.75, 2.32, r"prefix $x\,\|\,z_{1:t_j}$ + suffix $s$:", ha="center", va="center", fontsize=7.5)
    axa.text(5.75, 1.92, r"</think> The final answer is \$$\backslash$boxed{", ha="center", va="center", fontsize=7,
             family="monospace")
    axa.add_patch(FancyArrowPatch((5.75, 1.6), (5.75, 1.0), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=grey))
    axa.text(5.75, 0.6, r"greedy answer $a_j$ and its probability $c_j$ at every $t_j$", ha="center", va="center",
             fontsize=7.5)
    axa.text(5.75, 0.12, r"$\Rightarrow$ answer trajectory $(a_j, c_j)_{j=1}^{m}$", ha="center", va="center",
             fontsize=7.5)

    # (b) real trajectory ---------------------------------------------------------------------
    ps = trace["probes"]
    ts = [p["t"] for p in ps]
    cs = [math.exp(p["logp"]) if p["ans"] is not None else 0 for p in ps]
    oks = [p["ok"] for p in ps]
    axb.plot(ts, cs, color=grey, lw=0.8, zorder=1)
    axb.scatter(ts, cs, c=[green if o else red for o in oks], s=16, zorder=2, edgecolor="white", lw=0.4)
    prev = None
    for t, c, p in zip(ts, cs, ps):
        if p["ans"] != prev:
            axb.annotate(p["ans"], (t, c), textcoords="offset points", xytext=(0, -11 if p["ok"] else 5), ha="center", fontsize=6.5,
                         color=green if p["ok"] else red)
        prev = p["ans"]
    first = next(t for t, o in zip(ts, oks) if o)
    final = ps[-1]["ans"]
    j = len(ps) - 1
    while j > 0 and ps[j - 1]["ans"] == final:
        j -= 1
    stab = ts[j]
    axb.axvspan(stab, ts[-1], color="#F4D03F", alpha=0.18, lw=0)
    axb.axvline(first, color=green, lw=0.8, ls="--")
    axb.text(first - 30, 1.02, "oracle stop (first correct)", ha="right", va="bottom", fontsize=6.8, color=green)
    axb.text((stab + ts[-1]) / 2, 1.02, "answer fixed, thinking continues", ha="center", va="bottom",
             fontsize=6.8, color="#9A7D0A")
    axb.set_xlim(0, ts[-1] * 1.03)
    axb.set_ylim(0, 1.0)
    axb.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_xlabel("Thinking tokens")
    axb.set_ylabel("Probability $c_j$ of forced answer", fontsize=7.5)
    fig.text(0.535, 0.95, f"(b) A real flip trace (Qwen3-1.7B, GSM8K, gold answer {trace['gold']})",
             fontsize=8.5, weight="bold")
    axb.scatter([], [], c=green, s=16, label="correct")
    axb.scatter([], [], c=red, s=16, label="wrong")
    axb.legend(frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.2)
    axb.grid(alpha=0.25)
    fig.savefig(path, **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    main()
