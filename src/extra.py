"""Follow-up analyses on the answer trajectories (CPU only):

  transfer   stopping-rule thresholds tuned on one model, applied unchanged to another
  interval   how the main quantities change when probing every 256 or 512 tokens instead of 128
  detector   a learned stabilisation detector: logistic regression on label-free probe features that
             predicts whether the current answer is already the final one; stop when its score passes a
             threshold. Thresholds and weights are chosen with the same grouped 5-fold CV as the rules.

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

from src.analysis import (GRADE, all_rules, apply_rule, baseline, classify, cv_select, evaluate, load_traces,
                          oracle)

TOLS = (0.005, 0.02)


# ---------------------------------------------------------------- transfer
def pick_rule(traces, rules, tol):
    base_acc, _ = baseline(traces)
    ev = [evaluate(traces, ru) for ru in rules]
    ok = [(t, i) for i, (a, t) in enumerate(ev) if a >= base_acc - tol]
    return rules[min(ok)[1]] if ok else None


def transfer(runs):
    rules = all_rules()
    out = {}
    for tol in TOLS:
        picks = {m: pick_rule(tr, rules, tol) for m, tr in runs.items()}
        tab = {}
        for src, ru in picks.items():
            for dst, tr in runs.items():
                b_acc, b_tok = baseline(tr)
                a, t = evaluate(tr, ru) if ru else (b_acc, b_tok)
                tab[f"{src}->{dst}"] = dict(rule=f"{ru[0]}{ru[1]}" if ru else "full", acc=round(a, 4),
                                            delta_acc=round(a - b_acc, 4), saved=round(1 - t / b_tok, 4))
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


def interval(runs):
    rules = all_rules()
    out = {}
    for m, tr in runs.items():
        out[m] = {}
        for k in (1, 2, 4):
            t2 = thin(tr, k)
            b_acc, b_tok = baseline(t2)
            o_acc, o_tok = oracle(t2)
            n = len(t2)
            d = dict(every=128 * k, acc_oracle=round(o_acc, 4), oracle_saved=round(1 - o_tok / b_tok, 4),
                     flip_rate=round(sum(classify(r) == "flip" for r in t2) / n, 4))
            for tol in TOLS:
                cv = cv_select(t2, rules, tol=tol)
                d[f"cv_saved_{tol}"] = round(1 - cv["tokens"] / b_tok, 4)
                d[f"cv_delta_acc_{tol}"] = round(cv["acc"] - b_acc, 4)
            out[m][str(128 * k)] = d
    return out


# ---------------------------------------------------------------- learned stabilisation detector
FEATS = ["log_tokens", "conf", "logit_conf", "run_len", "log_run_tokens", "distinct", "changes", "hes_rate",
         "conf_mean3", "same_as_prev"]

_eq_cache: dict = {}


def same(a, b):
    if a is None or b is None:
        return False
    key = (a, b)
    if key not in _eq_cache:
        _eq_cache[key] = a == b or GRADE(a, b)
    return _eq_cache[key]


def probe_features(r):
    """Label-free features at every probe, using only probes up to and including it."""
    ps = r["probes"]
    rows, run, run_start, changes, seen = [], 0, 0, 0, []
    for j, p in enumerate(ps):
        if j > 0 and same(p["ans"], ps[j - 1]["ans"]):
            run += 1
        else:
            if j > 0:
                changes += 1
            run, run_start = 1, ps[j - 1]["t"] if j > 0 else 0
        if not any(same(p["ans"], s) for s in seen):
            seen.append(p["ans"])
        c = min(max(p["conf"], 1e-4), 1 - 1e-4)
        last = [q["conf"] for q in ps[max(0, j - 2): j + 1]]
        rows.append([math.log1p(p["t"]), p["conf"], math.log(c / (1 - c)), run, math.log1p(p["t"] - run_start),
                     len(seen), changes, 1000 * p["n_hes"] / max(p["t"], 1), sum(last) / len(last),
                     float(j > 0 and same(p["ans"], ps[j - 1]["ans"]))])
    return rows


def stable_labels(r):
    """1 if the answer at this probe equals the final answer and never changes afterwards."""
    ps = r["probes"]
    lab = [0] * len(ps)
    final = ps[-1]["ans"]
    for j in range(len(ps) - 1, -1, -1):
        if same(ps[j]["ans"], final):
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


def detector_eval(traces, scores, th):
    """Stop at the first probe whose score is >= th; answer that probe's answer."""
    acc = tok = 0.0
    for r, s in zip(traces, scores):
        j = next((i for i, v in enumerate(s) if v >= th), len(s) - 1)
        acc += r["probes"][j]["ok"]
        tok += r["probes"][j]["t"]
    return acc / len(traces), tok / len(traces)


def prepare(traces):
    return [np.array(probe_features(r)) for r in traces], [np.array(stable_labels(r)) for r in traces]


def train_detector(traces, feats, labels):
    X = np.vstack(feats)
    y = np.concatenate(labels).astype(float)
    return fit_logreg(X, y)


def choose_threshold(traces, scores, tol):
    b_acc, _ = baseline(traces)
    ev = [(detector_eval(traces, scores, th), th) for th in THRESH]
    ok = [(t, th) for (a, t), th in ev if a >= b_acc - tol]
    return min(ok)[1] if ok else None


def detector_cv(traces, feats, labels, tol, folds=5, seed=0):
    """Same grouped folds as analysis.cv_select: fit weights and threshold on four folds, test on the fifth."""
    ids = sorted({r["id"] for r in traces})
    random.Random(seed).shuffle(ids)
    fold_of = {pid: i % folds for i, pid in enumerate(ids)}
    acc = tok = 0.0
    picks = []
    for k in range(folds):
        tr = [i for i, r in enumerate(traces) if fold_of[r["id"]] != k]
        te = [i for i, r in enumerate(traces) if fold_of[r["id"]] == k]
        model = train_detector([traces[i] for i in tr], [feats[i] for i in tr], [labels[i] for i in tr])
        th = choose_threshold([traces[i] for i in tr], [model(feats[i]) for i in tr], tol)
        te_tr = [traces[i] for i in te]
        if th is None:
            a, t = baseline(te_tr)
        else:
            a, t = detector_eval(te_tr, [model(feats[i]) for i in te], th)
        picks.append(th)
        acc += a * len(te)
        tok += t * len(te)
    n = len(traces)
    return dict(acc=acc / n, tokens=tok / n, thresholds=picks)


def auc_np(s, y):
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = sums[inv] / cnt[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def detector(runs):
    rules = all_rules()
    prep = {m: prepare(tr) for m, tr in runs.items()}
    out = {"features": FEATS, "per_model": {}, "transfer": {}}
    for m, tr in runs.items():
        feats, labels = prep[m]
        b_acc, b_tok = baseline(tr)
        d = {}
        for tol in TOLS:
            cv = detector_cv(tr, feats, labels, tol)
            rc = cv_select(tr, rules, tol=tol)
            d[str(tol)] = dict(det_acc=round(cv["acc"], 4), det_delta_acc=round(cv["acc"] - b_acc, 4),
                               det_saved=round(1 - cv["tokens"] / b_tok, 4), det_thresholds=cv["thresholds"],
                               rule_delta_acc=round(rc["acc"] - b_acc, 4), rule_saved=round(1 - rc["tokens"] / b_tok, 4))
        # probe-level AUC for "answer is already final", out of fold
        ids = sorted({r["id"] for r in tr})
        random.Random(0).shuffle(ids)
        fold_of = {pid: i % 5 for i, pid in enumerate(ids)}
        S, Y = [], []
        for k in range(5):
            trn = [i for i, r in enumerate(tr) if fold_of[r["id"]] != k]
            tst = [i for i, r in enumerate(tr) if fold_of[r["id"]] == k]
            model = train_detector(None, [feats[i] for i in trn], [labels[i] for i in trn])
            for i in tst:
                S.append(model(feats[i]))
                Y.append(labels[i])
        d["probe_auc"] = round(auc_np(np.concatenate(S), np.concatenate(Y)), 4)
        d["share_probes_stable"] = round(float(np.concatenate(labels).mean()), 4)
        out["per_model"][m] = d
    # train on one model (all of it, threshold at tol 0.02 chosen there), apply unchanged to the others
    for tol in TOLS:
        tab = {}
        for src in runs:
            fs, ls = prep[src]
            model = train_detector(runs[src], fs, ls)
            th = choose_threshold(runs[src], [model(f) for f in fs], tol)
            for dst, tr in runs.items():
                b_acc, b_tok = baseline(tr)
                a, t = (detector_eval(tr, [model(f) for f in prep[dst][0]], th) if th is not None else (b_acc, b_tok))
                tab[f"{src}->{dst}"] = dict(threshold=th, delta_acc=round(a - b_acc, 4), saved=round(1 - t / b_tok, 4))
        out["transfer"][str(tol)] = tab
    return out


# ---------------------------------------------------------------- why rules work on one model and not another
def rule_precision(runs, k=4, tau=0.7):
    """For one fixed consistency+confidence rule: how often it fires before the end of thinking, and how often the
    answer it stops on is already the model's final answer."""
    from src.analysis import rule_cons_conf

    ru = rule_cons_conf(k, tau)
    out = {}
    for m, tr in runs.items():
        fire = agree = 0
        for r in tr:
            ps = r["probes"]
            j = next((i for i in range(len(ps) - 1) if ru[2](ps, i)), None)
            if j is not None:
                fire += 1
                agree += same(ps[j]["ans"], ps[-1]["ans"])
        out[m] = dict(rule=f"cons+conf k={k} tau={tau}", fires_early=round(fire / len(tr), 4),
                      stop_equals_final=round(agree / max(fire, 1), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=["transfer", "interval", "detector", "precision"])
    a = ap.parse_args()
    runs = {os.path.basename(rd.rstrip("/")): load_traces(rd) for rd in a.runs}
    path = os.path.join(a.out, "extra.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, fn in [("transfer", transfer), ("interval", interval), ("detector", detector), ("precision", rule_precision)]:
        if name in a.only:
            res[name] = fn(runs)
            print(name, "done", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
