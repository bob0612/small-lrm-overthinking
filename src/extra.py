"""Follow-up analyses on the answer trajectories (CPU only):

  transfer   stopping-rule thresholds tuned on one model, applied unchanged to another
  interval   how the main quantities change when probing every 256 or 512 tokens instead of 128
  detector   a learned stabilisation detector: logistic regression on label-free probe features that
             predicts whether the current answer is already the final one; stop when its score passes a
             threshold. Weights use the same grouped 5-fold CV as the rules, the threshold an inner 4-fold CV.
  datasets   rules tuned on GSM8K applied to MATH-500 and back (same model)
  curve      rule and detector at more tolerances, to compare them at matched held-out accuracy
  precision  how often one fixed rule fires early and whether its answer is then final

Usage: python -m src.extra results/qwen3-0.6b results/qwen3-1.7b results/qwen3-4b ... --out results/summary
Writes <out>/extra.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

import numpy as np

from src.analysis import (RuleMatrix, all_rules, baseline, classify, cv_select, folds_of, load_traces, oracle,
                          outcome, paired_ci, pick, rule_cons_conf)

TOLS = (0.005, 0.02)


TOLS_CURVE = (0.0025, 0.005, 0.01, 0.02, 0.03, 0.05)


def summary_of(cv, b_acc, b_tok):
    """Accuracy change against unrounded full-thinking accuracy, kept at 6 decimals so every table rounds the same
    number."""
    out = dict(acc=round(cv["acc"], 6), delta_acc=round(cv["acc"] - b_acc, 6), saved=round(1 - cv["tokens"] / b_tok, 6),
               net_saved=round(1 - cv["net_tokens"] / b_tok, 6))
    out.update({k: cv[k] for k in ("delta_acc_ci", "net_saved_ci") if k in cv})  # paired bootstrap, points / %
    return out


# ---------------------------------------------------------------- transfer
def transfer(runs, mats):
    """Rules picked on the source model's training folds, evaluated on the target model's held-out fold (the folds
    hold the same problems for every model, so no target problem is seen during selection)."""
    rules = all_rules()
    out = {}
    for tol in TOLS:
        tab = {}
        for src in runs:
            for dst, tr in runs.items():
                b_acc, b_tok = baseline(tr)
                cv = cv_select(None, rules, tol=tol, M=mats[src], target=mats[dst])
                tab[f"{src}->{dst}"] = dict(summary_of(cv, b_acc, b_tok), picks=cv["picks"])
        out[str(tol)] = tab
    return out


# ---------------------------------------------------------------- probe interval
def thin(traces, k):
    """Keep every k-th probe (and always the last one): probing every k*128 tokens."""
    out = []
    for r in traces:
        ps = r["probes"]
        keep = [p for i, p in enumerate(ps[:-1]) if (i + 1) % k == 0] + [ps[-1]]
        out.append(dict(r, probes=keep))
    return out


def interval(runs, mats):
    rules = all_rules()
    out = {}
    for m, tr in runs.items():
        out[m] = {}
        for k in (1, 2, 4):
            t2 = thin(tr, k)
            M = mats[m] if k == 1 else RuleMatrix(t2, rules)
            b_acc, b_tok = baseline(t2)
            o_acc, o_tok = oracle(t2)
            n = len(t2)
            d = dict(every=128 * k, acc_oracle=round(o_acc, 4), oracle_saved=round(1 - o_tok / b_tok, 4),
                     flip_rate=round(sum(classify(r) == "flip" for r in t2) / n, 4),
                     probe_overhead=round(sum(sum(p["cost"] for p in r["probes"][:-1]) for r in t2) / (b_tok * n), 4))
            for tol in TOLS:
                cv = cv_select(None, rules, tol=tol, M=M)
                s = summary_of(cv, b_acc, b_tok)
                d[f"cv_saved_{tol}"], d[f"cv_delta_acc_{tol}"], d[f"cv_net_saved_{tol}"] = s["saved"], s["delta_acc"], s["net_saved"]
            out[m][str(128 * k)] = d
    return out


# ---------------------------------------------------------------- learned stabilisation detector
FEATS = ["log_tokens", "conf", "logit_conf", "run_len", "log_run_tokens", "distinct", "changes", "hes_rate",
         "conf_mean3", "same_as_prev"]


def probe_features(r):
    """Label-free features at every probe, using only probes up to and including it (answers compared by class)."""
    ps = r["probes"]
    rows, run, run_start, changes, seen = [], 0, 0, 0, set()
    for j, p in enumerate(ps):
        same_prev = j > 0 and p["cls"] >= 0 and p["cls"] == ps[j - 1]["cls"]
        if same_prev:
            run += 1
        else:
            if j > 0:
                changes += 1
            run, run_start = 1, ps[j - 1]["t"] if j > 0 else 0
        seen.add(p["cls"])
        c = min(max(p["conf"], 1e-4), 1 - 1e-4)
        last = [q["conf"] for q in ps[max(0, j - 2): j + 1]]
        rows.append([math.log1p(p["t"]), p["conf"], math.log(c / (1 - c)), run, math.log1p(p["t"] - run_start),
                     len(seen), changes, 1000 * p["n_hes"] / max(p["t"], 1), sum(last) / len(last), float(same_prev)])
    return rows


def stable_labels(r):
    """1 if the answer at this probe equals the final answer and never changes afterwards."""
    ps = r["probes"]
    lab = [0] * len(ps)
    for j in range(len(ps) - 1, -1, -1):
        if ps[j]["cls"] == ps[-1]["cls"]:
            lab[j] = 1
        else:
            break
    return lab


def fit_logreg(X, y, l2=1e-2, iters=50):
    """Newton's method for L2-regularised logistic regression on standardised features."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + l2 * np.r_[w[:-1], 0]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-(np.hstack([(Xn - mu) / sd, np.ones((len(Xn), 1))]) @ w)))


THRESH = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]


def detector_stops(traces, scores, th):
    """(correct, thinking tokens, thinking + probe tokens) per trace when stopping at the first probe with score >= th."""
    return [outcome(r, next((i for i, v in enumerate(s) if v >= th), len(s) - 1)) for r, s in zip(traces, scores)]


def detector_eval(traces, scores, th):
    res = detector_stops(traces, scores, th)
    n = len(res)
    return sum(x[0] for x in res) / n, sum(x[1] for x in res) / n, sum(x[2] for x in res) / n


def train_detector(feats, labels):
    return fit_logreg(np.vstack(feats), np.concatenate(labels).astype(float))


def choose_threshold(traces, scores, tol):
    """Threshold with the lowest net cost among those within tol of full accuracy; None when full thinking without
    probes is cheaper (the same objective as the rules)."""
    b_acc, b_tok = baseline(traces)
    ok = [(c, th) for th in THRESH for a, _, c in [detector_eval(traces, scores, th)] if a >= b_acc - tol - 1e-12]
    return min(ok)[1] if ok and min(ok)[0] < b_tok else None


def fit_and_threshold(traces, feats, labels, idx, tol, inner=4):
    """Fit on traces idx; choose the threshold on out-of-fold scores from an inner grouped CV over the same traces,
    so the threshold is never chosen on scores the model was fitted to."""
    sub = [traces[i] for i in idx]
    f_in = folds_of(sub, inner, seed=1)
    oof = [None] * len(idx)
    for k in range(inner):
        trn = [idx[i] for i in range(len(idx)) if f_in[i] != k]
        m = train_detector([feats[i] for i in trn], [labels[i] for i in trn])
        for i in range(len(idx)):
            if f_in[i] == k:
                oof[i] = m(feats[idx[i]])
    th = choose_threshold(sub, oof, tol)
    return train_detector([feats[i] for i in idx], [labels[i] for i in idx]), th


def detector_cv(traces, feats, labels, tol, target=None, folds=5):
    """Grouped 5-fold CV with the same folds as the rules. With `target` = (traces, feats) of another model, the
    detector is fitted on this model's training folds and evaluated on the target model's held-out fold."""
    tt, tf = target or (traces, feats)
    fs, ft = folds_of(traces, folds), folds_of(tt, folds)
    acc = tok = net = 0.0
    picks = []
    ok_ho, net_ho = np.zeros(len(tt)), np.zeros(len(tt))
    for k in range(folds):
        idx = [i for i in range(len(traces)) if fs[i] != k]
        te = [i for i in range(len(tt)) if ft[i] == k]
        model, th = fit_and_threshold(traces, feats, labels, idx, tol)
        if th is None:
            res = [(tt[i]["probes"][-1]["ok"], tt[i]["probes"][-1]["t"], tt[i]["probes"][-1]["t"]) for i in te]
        else:
            res = detector_stops([tt[i] for i in te], [model(tf[i]) for i in te], th)
        for i, x in zip(te, res):
            ok_ho[i], net_ho[i] = x[0], x[2]
        picks.append(th)
        acc, tok, net = acc + sum(x[0] for x in res), tok + sum(x[1] for x in res), net + sum(x[2] for x in res)
    n = len(tt)
    base_ok = np.array([r["probes"][-1]["ok"] for r in tt], float)
    base_tok = np.array([r["probes"][-1]["t"] for r in tt], float)
    ci = paired_ci(tt, np.ones(n, bool), ok_ho, net_ho, base_ok, base_tok)
    return dict(acc=acc / n, tokens=tok / n, net_tokens=net / n, thresholds=picks, **ci)


def auc_np(s, y):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)  # average ranks for ties
    sums = np.bincount(inv, ranks)
    ranks = sums[inv] / cnt[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def detector(runs, mats=None):
    prep = {m: ([np.array(probe_features(r)) for r in tr], [np.array(stable_labels(r)) for r in tr]) for m, tr in runs.items()}
    out = {"features": FEATS, "per_model": {}, "transfer": {}}
    for m, tr in runs.items():
        feats, labels = prep[m]
        b_acc, b_tok = baseline(tr)
        d = {}
        for tol in TOLS:
            cv = detector_cv(tr, feats, labels, tol)
            d[str(tol)] = dict(summary_of(cv, b_acc, b_tok), thresholds=cv["thresholds"])
        # Probe-level AUC for "the answer is already final", out of fold. The last probe of a trace is final by
        # definition and is left out.
        fo = folds_of(tr)
        S, Y = [], []
        for k in range(5):
            model = train_detector([feats[i] for i in range(len(tr)) if fo[i] != k],
                                   [labels[i] for i in range(len(tr)) if fo[i] != k])
            for i in range(len(tr)):
                if fo[i] == k and len(labels[i]) > 1:
                    S.append(model(feats[i])[:-1])
                    Y.append(labels[i][:-1])
        d["probe_auc"] = round(auc_np(np.concatenate(S), np.concatenate(Y)), 4)
        d["share_probes_stable"] = round(float(np.concatenate(Y).mean()), 4)
        out["per_model"][m] = d
    for tol in TOLS:
        tab = {}
        for src in runs:
            for dst, tr in runs.items():
                b_acc, b_tok = baseline(tr)
                cv = detector_cv(runs[src], *prep[src], tol, target=(tr, prep[dst][0]))
                tab[f"{src}->{dst}"] = dict(summary_of(cv, b_acc, b_tok), thresholds=cv["thresholds"])
        out["transfer"][str(tol)] = tab
    return out


# ---------------------------------------------------------------- transfer across datasets
def dataset_transfer(runs, mats):
    """Rules picked on all GSM8K traces of a model, evaluated on all its MATH-500 traces, and the reverse. The two
    datasets share no problems, so no fold split is needed."""
    rules = all_rules()
    out = {}
    for m, tr in runs.items():
        M = mats[m]
        mask = {d: np.array([r["dataset"] == d for r in tr]) for d in ("gsm8k", "math500")}
        for tol in TOLS:
            for a, b in (("gsm8k", "math500"), ("math500", "gsm8k")):
                i = pick(M, mask[a], tol)
                te = mask[b]
                b_acc, b_tok = M.base_ok[te].mean(), M.base_tok[te].mean()
                if i is None:
                    cv = dict(acc=b_acc, tokens=b_tok, net_tokens=b_tok)
                    name = "full"
                else:
                    cv = dict(acc=M.ok[i, te].mean(), tokens=M.tok[i, te].mean(), net_tokens=M.net[i, te].mean())
                    name = f"{rules[i][0]}{rules[i][1]}"
                out.setdefault(m, {}).setdefault(str(tol), {})[f"{a}->{b}"] = dict(summary_of(cv, b_acc, b_tok), pick=name)
    return out


# ---------------------------------------------------------------- matched-accuracy comparison
def curve(runs, mats):
    """Held-out accuracy change and savings of the CV rule and the detector at several tolerances. A rule is the
    best of 206 candidates on the training folds, so its held-out loss tends to exceed the tolerance; comparing the
    two at matched held-out loss removes that difference."""
    rules = all_rules()
    out = {}
    for m, tr in runs.items():
        b_acc, b_tok = baseline(tr)
        feats, labels = [np.array(probe_features(r)) for r in tr], [np.array(stable_labels(r)) for r in tr]
        d = {"rule": {}, "detector": {}}
        for tol in TOLS_CURVE:
            d["rule"][str(tol)] = summary_of(cv_select(None, rules, tol=tol, M=mats[m]), b_acc, b_tok)
            d["detector"][str(tol)] = summary_of(detector_cv(tr, feats, labels, tol), b_acc, b_tok)
        out[m] = d
    return out


# ---------------------------------------------------------------- why rules work on one model and not another
def rule_precision(runs, mats=None, k=4, tau=0.7):
    """For one fixed consistency+confidence rule: how often it fires before the end of thinking, and how often the
    answer it stops on is already the model's final answer."""
    ru = rule_cons_conf(k, tau)
    out = {}
    for m, tr in runs.items():
        fire = agree = 0
        for r in tr:
            ps = r["probes"]
            j = next((i for i in range(len(ps) - 1) if ru[2](ps, i)), None)
            if j is not None:
                fire += 1
                agree += ps[j]["cls"] == ps[-1]["cls"]
        out[m] = dict(rule=f"cons+conf k={k} tau={tau}", fires_early=round(fire / len(tr), 4),
                      stop_equals_final=round(agree / max(fire, 1), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=["transfer", "interval", "detector", "datasets", "curve", "precision"])
    a = ap.parse_args()
    runs = {os.path.basename(rd.rstrip("/")): load_traces(rd) for rd in a.runs}
    rules = all_rules()
    need_mats = {"transfer", "interval", "datasets", "curve"} & set(a.only)
    mats = {m: RuleMatrix(tr, rules) for m, tr in runs.items()} if need_mats else None
    path = os.path.join(a.out, "extra.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, fn in [("transfer", transfer), ("interval", interval), ("detector", detector),
                     ("datasets", dataset_transfer), ("curve", curve), ("precision", rule_precision)]:
        if name in a.only:
            res[name] = fn(runs, mats)
            print(name, "done", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
