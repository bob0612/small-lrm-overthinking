"""Analysis of answer trajectories: harmful overthinking, oracle frontier, label-free
stopping rules (with cross-validated thresholds), and predictors of flips.

Usage: python -m src.analysis results/qwen3-0.6b results/qwen3-1.7b ... --out results/summary
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src.grade import Grader, normalize  # noqa: E402

GRADE = Grader()


# ---------------------------------------------------------------- loading
# Tokens a probe adds on top of the thinking: the suffix (newline, </think>, blank line, "The final answer is
# $\\boxed{" = 11 tokens for the Qwen tokenizers) plus the decoded answer and its closing brace. The answer is
# counted as one token per character, an upper bound for these tokenizers (digits are single tokens); a probe
# that never closed its box used the full 40-token decode budget.
PROBE_SUFFIX_TOKENS = 11
PROBE_MAX_NEW = 40


def probe_cost(p: dict) -> int:
    return PROBE_SUFFIX_TOKENS + (len(p["ans"]) + 1 if p["ans"] is not None else PROBE_MAX_NEW)


_EQ: dict = {}


def equivalent(a: str, b: str) -> bool:
    """Two answers name the same value (normalised string match, else math-verify)."""
    k = (a, b)
    if k not in _EQ:
        _EQ[k] = GRADE(a, b)
    return _EQ[k]


def assign_classes(r: dict) -> None:
    """Label every probe with an answer class: probes whose answers are equivalent share a class (-1: no answer).
    Rules and the detector compare classes, so '0.5' and '\\frac{1}{2}' count as the same answer."""
    reps: list[tuple[str, str]] = []
    for p in r["probes"]:
        a = p["ans"]
        if a is None:
            p["cls"] = -1
            continue
        n = normalize(a)
        for i, (rn, ra) in enumerate(reps):
            if n == rn or equivalent(a, ra):
                p["cls"] = i
                break
        else:
            reps.append((n, a))
            p["cls"] = len(reps) - 1


def load_traces(run_dir: str) -> list[dict]:
    out = []
    path = os.path.join(run_dir, "traces.jsonl")
    if not os.path.exists(path):  # the copy in git drops the thinking text to stay small
        path = os.path.join(run_dir, "traces_probes.jsonl")
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            for p in r["probes"]:
                p["ok"] = GRADE(p["ans"], r["gold"])
                p["conf"] = math.exp(p["logp"]) if p["ans"] is not None else 0.0
                p["cost"] = probe_cost(p)
            has_nat = r["natural_answer"] is not None
            r["natural_ok"] = GRADE(r["natural_answer"], r["gold"]) if has_nat else r["probes"][-1]["ok"]
            # The generation budget (8,192 tokens) covers thinking and answer. A trace that closes its thinking
            # but runs out of budget before boxing an answer has no natural answer; it keeps the forced probe at
            # the end of thinking as its final answer and is flagged here.
            r["answer_cut"] = (not r["truncated"]) and not has_nat
            # The forced probe at the end of thinking is a noisy reading of the model's answer (small
            # models sometimes drop a sign or a root when forced to box at once). When the model wrote
            # its own boxed answer after </think>, that answer is what full thinking returns, so it
            # replaces the last probe. We keep the forced one to measure probe noise.
            last = r["probes"][-1]
            r["end_probe_ok"] = last["ok"]
            r["end_probe_ans"] = last["ans"]
            if has_nat and not r["truncated"]:
                last["ans"], last["ok"] = r["natural_answer"], r["natural_ok"]
                last["cost"] = probe_cost(last)
            assign_classes(r)
            out.append(r)
    return out


# ---------------------------------------------------------------- per-trace facts
def classify(r: dict) -> str:
    oks = [p["ok"] for p in r["probes"]]
    if not any(oks):
        return "never"
    if oks[-1]:
        return "kept" if oks.index(True) < len(oks) - 1 else "late"
    return "flip"  # was correct at some point, wrong when thinking ended


def flip_rate(traces) -> float:
    return sum(classify(r) == "flip" for r in traces) / max(len(traces), 1)


def first_correct_t(r: dict) -> int | None:
    for p in r["probes"]:
        if p["ok"]:
            return p["t"]
    return None


# ---------------------------------------------------------------- stopping rules
# A rule looks at the probes seen so far and says stop or not. The answer is the answer of the probe where it
# stops; the cost is the number of thinking tokens used up to there. Each rule also says which probes a deployment
# has to compute: rule[3](ps) is the index of the first probe it ever reads (None: only the probe where it stops,
# as for a fixed budget, which simply caps thinking at B and forces one answer if the trace gets there).
def _first_at(ps, tmin):
    return next((i for i, p in enumerate(ps) if p["t"] >= tmin), len(ps) - 1)


def rule_fixed(B):
    return ("fixed", {"B": B}, lambda ps, j: ps[j]["t"] >= B, lambda ps: None)


def rule_cons(k, tmin=0):
    def f(ps, j):
        if j + 1 < k or ps[j]["t"] < tmin:
            return False
        c = ps[j]["cls"]
        return c >= 0 and all(ps[i]["cls"] == c for i in range(j - k + 1, j))

    return ("consistency", {"k": k, "tmin": tmin}, f, lambda ps: max(0, _first_at(ps, tmin) - k + 1))


def rule_conf(tau, tmin=0):
    return ("confidence", {"tau": tau, "tmin": tmin}, lambda ps, j: ps[j]["t"] >= tmin and ps[j]["conf"] >= tau,
            lambda ps: _first_at(ps, tmin))


def rule_cons_conf(k, tau, tmin=0):
    c = rule_cons(k, tmin)[2]
    return ("cons+conf", {"k": k, "tau": tau, "tmin": tmin}, lambda ps, j: ps[j]["conf"] >= tau and c(ps, j),
            lambda ps: max(0, _first_at(ps, tmin) - k + 1))


def all_rules():
    rules = [rule_fixed(B) for B in (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144)]
    rules += [rule_cons(k, tmin) for k in (2, 3, 4, 5, 6, 8, 10, 12) for tmin in (0, 256, 512, 1024)]
    rules += [rule_conf(t, tmin) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99) for tmin in (0, 512, 1024)]
    rules += [rule_cons_conf(k, t, tmin) for k in (2, 3, 4, 5, 6, 8, 10, 12) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
              for tmin in (0, 512, 1024)]
    return rules


def stop_index(r: dict, rule) -> int:
    ps = r["probes"]
    for j in range(len(ps)):
        if rule[2](ps, j):
            return j
    return len(ps) - 1


def outcome(r: dict, j: int, first: int | None = 0) -> tuple[bool, int, int]:
    """(correct, thinking tokens, thinking + probe tokens) when stopping at probe j, having computed the probes from
    index `first` on (None: only probe j). Stopping at the last probe means thinking ran to its natural end, so the
    last probe is not needed."""
    ps = r["probes"]
    j = min(j, len(ps) - 1)
    lo = j if first is None else min(first, j)
    hi = j + 1 if j < len(ps) - 1 else len(ps) - 1
    probes = sum(p["cost"] for p in ps[lo:hi])
    return ps[j]["ok"], ps[j]["t"], ps[j]["t"] + probes


def rule_outcome(r: dict, rule) -> tuple[bool, int, int]:
    return outcome(r, stop_index(r, rule), rule[3](r["probes"]))


def apply_rule(r: dict, rule) -> tuple[bool, int]:
    ok, t, _ = rule_outcome(r, rule)
    return ok, t


def evaluate(traces, rule):
    res = [apply_rule(r, rule) for r in traces]
    return sum(a for a, _ in res) / len(res), sum(t for _, t in res) / len(res)


def oracle(traces):
    """Stop at the first probe whose answer is correct (needs the gold answer)."""
    acc = sum(any(p["ok"] for p in r["probes"]) for r in traces) / len(traces)
    tok = sum(first_correct_t(r) or r["probes"][-1]["t"] for r in traces) / len(traces)
    return acc, tok


def baseline(traces):
    return (sum(r["probes"][-1]["ok"] for r in traces) / len(traces),
            sum(r["probes"][-1]["t"] for r in traces) / len(traces))


# ---------------------------------------------------------------- cross-validated selection
class RuleMatrix:
    """Outcome of every rule on every trace, computed once: correct (R x N), thinking tokens, thinking + probe tokens."""

    def __init__(self, traces, rules):
        self.traces, self.rules = traces, rules
        R, N = len(rules), len(traces)
        self.ok, self.tok, self.net = np.zeros((R, N)), np.zeros((R, N)), np.zeros((R, N))
        for i, ru in enumerate(rules):
            for n, r in enumerate(traces):
                self.ok[i, n], self.tok[i, n], self.net[i, n] = rule_outcome(r, ru)
        self.base_ok = np.array([r["probes"][-1]["ok"] for r in traces], float)
        self.base_tok = np.array([r["probes"][-1]["t"] for r in traces], float)


def folds_of(traces, folds=5, seed=0):
    """Grouped folds: both samples of a problem share a fold. Problem ids are the same for every model, so a model's
    fold k holds the same problems as any other model's fold k."""
    ids = sorted({r["id"] for r in traces})
    random.Random(seed).shuffle(ids)
    fold_of = {pid: i % folds for i, pid in enumerate(ids)}
    return np.array([fold_of[r["id"]] for r in traces])


def pick(M: RuleMatrix, mask, tol):
    """Index of the rule with the lowest net cost (thinking plus probe tokens) on `mask` whose accuracy is within tol
    of full thinking, or None when full thinking without probes is cheaper than every qualifying rule."""
    base = M.base_ok[mask].mean()
    acc = M.ok[:, mask].mean(1)
    net = M.net[:, mask].mean(1)
    ok = np.where(acc >= base - tol - 1e-12)[0]
    if not len(ok):
        return None
    i = int(ok[np.argmin(net[ok])])
    return i if net[i] < M.base_tok[mask].mean() else None


def cv_select(traces, rules, folds=5, tol=0.005, seed=0, M=None, sel=None, target=None):
    """For each fold, pick on the other folds the rule with the lowest net cost whose accuracy is within `tol` of full
    thinking, and report its accuracy and costs on the held-out fold (thinking tokens, and thinking plus probe tokens;
    a fold where full thinking without probes is cheapest runs full thinking). `sel` restricts the evaluation to a subset of
    traces. With `target` (another RuleMatrix on the same problems), rules are picked on this model's training folds
    and evaluated on the target model's held-out fold."""
    M = M or RuleMatrix(traces, rules)
    T = target or M
    fs, ft = folds_of(M.traces, folds, seed), folds_of(T.traces, folds, seed)
    if target is None and sel is not None:
        ms = mt = np.asarray(sel, bool)
    else:
        ms, mt = np.ones(len(M.traces), bool), np.ones(len(T.traces), bool)
    picks, acc, tok, net, n = [], 0.0, 0.0, 0.0, 0
    ok_ho, net_ho = np.full(len(T.traces), np.nan), np.full(len(T.traces), np.nan)  # held-out outcome per trace
    for k in range(folds):
        tr = (fs != k) & ms
        te = (ft == k) & mt
        if not te.any():
            continue
        i = pick(M, tr, tol)
        if i is None:
            ok_ho[te], net_ho[te] = T.base_ok[te], T.base_tok[te]
            a, t, c = T.base_ok[te].sum(), T.base_tok[te].sum(), T.base_tok[te].sum()
            picks.append("full")
        else:
            ok_ho[te], net_ho[te] = T.ok[i, te], T.net[i, te]
            a, t, c = T.ok[i, te].sum(), T.tok[i, te].sum(), T.net[i, te].sum()
            ru = M.rules[i]
            picks.append(f"{ru[0]}{ru[1]}")
        acc, tok, net, n = acc + a, tok + t, net + c, n + te.sum()
    b_acc = T.base_ok[mt].mean()
    ci = paired_ci(T.traces, mt, ok_ho, net_ho, T.base_ok, T.base_tok)
    return dict(acc=acc / n, delta_acc=round(acc / n - b_acc, 6), tokens=tok / n, net_tokens=net / n, picks=picks, **ci)


def paired_ci(traces, mask, ok, net, base_ok, base_tok, B=1000, seed=0):
    """95% CIs for the held-out accuracy change (points) and net saving (%) against full thinking on the same traces,
    from a bootstrap over problems (both samples of a problem resampled together). The CV picks are held fixed, so the
    interval reflects which problems were evaluated, not the variability of the selection."""
    idx = np.where(np.asarray(mask, bool))[0]
    by = defaultdict(list)
    for i in idx:
        by[traces[i]["id"]].append(i)
    groups = list(by.values())
    d_ok = np.array([ok[g].sum() - base_ok[g].sum() for g in groups])
    s_net, s_tok, cnt = (np.array([net[g].sum() for g in groups]), np.array([base_tok[g].sum() for g in groups]),
                         np.array([len(g) for g in groups]))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=B)  # bootstrap counts per problem
    da = 100 * (w @ d_ok) / (w @ cnt)
    ns = 100 * (1 - (w @ s_net) / (w @ s_tok))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return dict(delta_acc_ci=q(da), net_saved_ci=q(ns))


# ---------------------------------------------------------------- statistics
def bootstrap_ci(traces, fn, B=1000, seed=0):
    by = defaultdict(list)
    for r in traces:
        by[r["id"]].append(r)
    ids = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        sample = [r for pid in (rng.choice(ids) for _ in ids) for r in by[pid]]
        vals.append(fn(sample))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def auc(pos, neg):
    """Mann-Whitney AUC: probability a random positive scores above a random negative."""
    if not pos or not neg:
        return float("nan")
    s = 0.0
    for p in pos:
        for q in neg:
            s += 1.0 if p > q else 0.5 if p == q else 0.0
    return s / (len(pos) * len(neg))


def flip_predictors(traces):
    """Flip versus kept traces (late traces have no thinking after their first correct answer and are left out):
    which signals, known at the first correct probe without the gold answer, separate the two? Nothing here uses
    the length of the rest of the trace."""
    feats = defaultdict(lambda: ([], []))
    for r in traces:
        c = classify(r)
        if c not in ("flip", "kept"):
            continue
        ps = r["probes"]
        j = next(i for i, p in enumerate(ps) if p["ok"])
        f = {
            "conf_at_first_correct": ps[j]["conf"],
            "tokens_so_far": float(ps[j]["t"]),
            "distinct_answers_so_far": float(len({p["cls"] for p in ps[: j + 1]})),
            "hesitations_per_1k_tokens_so_far": 1000 * ps[j]["n_hes"] / max(ps[j]["t"], 1),
            "difficulty_level": r.get("level", 0),  # GSM8K 0, MATH-500 levels 1-5, AIME 6
        }
        for k, v in f.items():
            feats[k][0 if c == "flip" else 1].append(v)
    return {k: dict(auc_flip_vs_kept=round(auc(a, b), 3), n_flip=len(a), n_kept=len(b),
                    mean_flip=round(sum(a) / max(len(a), 1), 3), mean_kept=round(sum(b) / max(len(b), 1), 3))
            for k, (a, b) in feats.items()}


def trajectory_curve(traces, bins=20):
    """Accuracy of the probed answer as a function of the fraction of thinking done."""
    acc = [[0, 0] for _ in range(bins + 1)]
    for r in traces:
        L = max(r["probes"][-1]["t"], 1)
        for b in range(bins + 1):
            x = b / bins * L
            # answer of the latest probe at or before x (no answer yet -> wrong)
            ok = False
            for p in r["probes"]:
                if p["t"] <= x + 1e-9:
                    ok = p["ok"]
                else:
                    break
            acc[b][0] += ok
            acc[b][1] += 1
    return [round(a / max(n, 1), 4) for a, n in acc]


def stabilization_index(r: dict) -> int:
    """First probe from which every probed answer equals the final one."""
    ps = r["probes"]
    j = len(ps) - 1
    while j > 0 and ps[j - 1]["cls"] == ps[-1]["cls"]:
        j -= 1
    return j


def stabilization_fraction(r: dict, unit: str = "t") -> float:
    """Fraction of the thinking (in tokens, or in characters with unit='chars') before the answer stabilises."""
    ps = r["probes"]
    return ps[stabilization_index(r)][unit] / max(ps[-1][unit], 1)


# ---------------------------------------------------------------- report
def summarize(traces, M: RuleMatrix | None = None, sel=None):
    """All per-model numbers for the traces selected by `sel` (a boolean mask over M.traces)."""
    rules = all_rules()
    M = M or RuleMatrix(traces, rules)
    sel = np.ones(len(M.traces), bool) if sel is None else np.asarray(sel, bool)
    traces = [r for r, s in zip(M.traces, sel) if s]
    cats = defaultdict(int)
    for r in traces:
        cats[classify(r)] += 1
    n = len(traces)
    ever = n - cats["never"]
    base = baseline(traces)
    orc = oracle(traces)
    curve = [dict(rule=ru[0], params=ru[1], acc=round(float(M.ok[i, sel].mean()), 4),
                  tokens=round(float(M.tok[i, sel].mean()), 1), net_tokens=round(float(M.net[i, sel].mean()), 1))
             for i, ru in enumerate(rules)]
    wasted = [1 - (first_correct_t(r) / max(r["probes"][-1]["t"], 1)) for r in traces
              if classify(r) in ("kept", "late", "flip")]
    nat = [r for r in traces if r["natural_answer"] is not None and not r["truncated"]]
    natural = [r for r in traces if not r["truncated"]]
    cv = {str(t): cv_select(None, rules, tol=t, M=M, sel=sel) for t in (0.005, 0.01, 0.02, 0.05)}
    return dict(
        n_traces=n, n_problems=len({r["id"] for r in traces}),
        probe_noise_at_end=round(sum(r["end_probe_ok"] != r["natural_ok"] for r in nat) / max(len(nat), 1), 4),
        answer_cut=sum(r["answer_cut"] for r in traces),
        mean_probes=round(sum(len(r["probes"]) for r in traces) / n, 2),
        probe_overhead=round(sum(sum(p["cost"] for p in r["probes"][:-1]) for r in traces)
                             / max(sum(r["probes"][-1]["t"] for r in traces), 1), 4),
        acc_end=round(base[0], 4), acc_end_ci=[round(x, 4) for x in bootstrap_ci(traces, lambda s: baseline(s)[0])],
        acc_natural=round(sum(r["natural_ok"] for r in traces) / n, 4),
        tokens_end=round(base[1], 1), truncated=round(sum(r["truncated"] for r in traces) / n, 4),
        acc_oracle=round(orc[0], 4), tokens_oracle=round(orc[1], 1),
        categories=dict(cats),
        flip_rate=round(cats["flip"] / n, 4),
        flip_rate_ci=[round(x, 4) for x in bootstrap_ci(traces, lambda s: sum(classify(r) == "flip" for r in s) / len(s))],
        flip_share_of_ever_correct=round(cats["flip"] / max(ever, 1), 4),
        # A truncated trace's last answer is forced at the budget cap, not written by the model; flips among traces that
        # end their thinking naturally are the model abandoning a correct answer on its own.
        flips_truncated=sum(classify(r) == "flip" and r["truncated"] for r in traces),
        flip_rate_natural=round(flip_rate(natural), 4),
        flip_rate_natural_ci=[round(x, 4) for x in bootstrap_ci(natural, flip_rate)],
        mean_wasted_fraction_after_first_correct=round(sum(wasted) / max(len(wasted), 1), 4),
        rules=curve,
        cv=cv["0.005"],
        cv_by_tolerance={k: v for k, v in cv.items() if k != "0.005"},
        flip_predictors=flip_predictors(natural),
        flip_predictors_incl_truncated=flip_predictors(traces),
        trajectory=trajectory_curve(traces),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allres = {}
    for rd in a.runs:
        tr = load_traces(rd)
        M = RuleMatrix(tr, all_rules())
        name = os.path.basename(rd.rstrip("/"))
        res = {"all": summarize(tr, M)}
        for ds in sorted({r["dataset"] for r in tr}):
            res[ds] = summarize(tr, M, [r["dataset"] == ds for r in tr])
        if any(r["dataset"] == "math500" for r in tr):
            for lv in range(1, 6):
                sel = [r["dataset"] == "math500" and r["level"] == lv for r in tr]
                if any(sel):
                    sub = [r for r, s in zip(tr, sel) if s]
                    res[f"math500-L{lv}"] = dict(n_traces=len(sub), acc_end=round(baseline(sub)[0], 4),
                                                 acc_oracle=round(oracle(sub)[0], 4),
                                                 flip_rate=round(sum(classify(r) == "flip" for r in sub) / len(sub), 4),
                                                 flip_rate_ci=[round(x, 4) for x in bootstrap_ci(
                                                     sub, lambda s: sum(classify(r) == "flip" for r in s) / len(s))],
                                                 tokens_end=round(baseline(sub)[1], 1),
                                                 truncated=round(sum(r["truncated"] for r in sub) / len(sub), 4),
                                                 flip_rate_natural=round(flip_rate(nat_sub := [r for r in sub if not r["truncated"]]), 4),
                                                 flip_rate_natural_ci=[round(x, 4) for x in bootstrap_ci(nat_sub, flip_rate)])
        stab = [stabilization_fraction(r) for r in tr]
        res["all"]["mean_stabilization_fraction"] = round(sum(stab) / len(stab), 4)
        ip = os.path.join(rd, "intervene.jsonl")
        if os.path.exists(ip):
            res["intervene"] = summarize_intervene(ip, tr)
        allres[name] = res
        print(name, json.dumps({k: res["all"][k] for k in ("acc_end", "acc_oracle", "flip_rate", "tokens_end", "tokens_oracle", "cv")}), flush=True)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(allres, f, indent=1)


# ---------------------------------------------------------------- commitment test
def summarize_intervene(path: str, traces: list[dict] | None = None, B: int = 2000) -> dict:
    """Commitment test. Traces were sampled with up to 50 per outcome category (kept, flip, late), so flips are
    over-represented; whole-population numbers weight each category by its share of the sampling frame (sample 0,
    not truncated, ever correct) and confidence intervals resample traces within categories. Whether a cut lies
    after the stabilisation point is decided in characters, the unit in which the cut was made. Both the cut and the
    probes are moved back to a line end, so a nominal position at or after the stabilisation probe gives a cut at or
    after it whenever that probe sits at a line end (the thinking text needed to check the rest is not kept).
    Rows that needed a forced answer stay in: dropping them would condition on an outcome of the corruption."""
    rows = [json.loads(line) for line in open(path)]
    frame = [r for r in (traces or []) if r["sample"] == 0 and not r["truncated"] and classify(r) != "never"]
    by_id = {r["id"]: r for r in frame}
    pop = defaultdict(int)
    for r in frame:
        pop[classify(r)] += 1

    def changed(r):
        return not (r["answer"] is not None and r["orig_answer"] is not None and GRADE(r["answer"], r["orig_answer"]))

    pairs = {}
    for r in rows:
        pairs.setdefault((r["id"], r["pos"]), {})[r["cond"]] = r
    P = []
    for (pid, pos), v in sorted(pairs.items()):
        if len(v) != 2:
            continue
        cl, co = v["clean"], v["corrupt"]
        tr = by_id.get(pid)
        after = (pos >= stabilization_fraction(tr, "chars")) if tr else bool(cl.get("after_stab"))
        P.append(dict(id=pid, pos=pos, cat=cl["category"], after=after,
                      clean=changed(cl), corrupt=changed(co),
                      clean_ok=cl["answer"] is not None and GRADE(cl["answer"], cl["gold"]),
                      corrupt_ok=co["answer"] is not None and GRADE(co["answer"], co["gold"]),
                      forced_clean=bool(cl.get("forced", cl["answer"] is None)),
                      forced_corrupt=bool(co.get("forced", co["answer"] is None))))
    cats = sorted({p["cat"] for p in P})
    w = {c: pop[c] for c in cats} if all(pop[c] for c in cats) else {c: 1 for c in cats}
    W = sum(w.values())

    def stats(Q):
        if not Q:
            return None
        n = len(Q)
        return dict(clean=sum(q["clean"] for q in Q) / n, corrupt=sum(q["corrupt"] for q in Q) / n,
                    acc_drop=sum(q["clean_ok"] - q["corrupt_ok"] for q in Q) / n,
                    forced_clean=sum(q["forced_clean"] for q in Q) / n, forced_corrupt=sum(q["forced_corrupt"] for q in Q) / n)

    def weighted(Q):
        per = {c: stats([q for q in Q if q["cat"] == c]) for c in cats}
        per = {c: v for c, v in per.items() if v}
        tw = sum(w[c] for c in per)
        return {k: sum(w[c] * per[c][k] for c in per) / tw for k in next(iter(per.values()))}

    def boot(Q, fn):
        """Stratified cluster bootstrap: resample traces within each category."""
        by = defaultdict(lambda: defaultdict(list))
        for q in Q:
            by[q["cat"]][q["id"]].append(q)
        rng = random.Random(0)
        vals = []
        for _ in range(B):
            S = []
            for c, d in by.items():
                ids = list(d)
                for _ in ids:
                    S += d[rng.choice(ids)]
            vals.append(fn(S))
        vals.sort()
        return [round(vals[int(0.025 * B)], 4), round(vals[int(0.975 * B) - 1], 4)]

    def block(Q, weigh):
        if not Q:
            return None
        s = weighted(Q) if weigh else stats(Q)
        eff = lambda S: (lambda x: x["corrupt"] - x["clean"])(weighted(S) if weigh else stats(S))
        return dict(n_pairs=len(Q), n_traces=len({q["id"] for q in Q}), clean=round(s["clean"], 4),
                    corrupt=round(s["corrupt"], 4), effect=round(s["corrupt"] - s["clean"], 4), ci=boot(Q, eff),
                    acc_drop=round(s["acc_drop"], 4), forced_clean=round(s["forced_clean"], 4),
                    forced_corrupt=round(s["forced_corrupt"], 4))

    out = dict(population=dict(pop), weights={c: round(w[c] / W, 4) for c in cats})
    out["weighted"] = block(P, True)
    out["unweighted"] = block(P, False)
    out["by_category"] = {c: block([q for q in P if q["cat"] == c], False) for c in cats}
    kept = [q for q in P if q["cat"] == "kept"]
    out["kept_before_stabilization"] = block([q for q in kept if not q["after"]], False)
    out["kept_after_stabilization"] = block([q for q in kept if q["after"]], False)
    out["by_position"] = {str(p): block([q for q in P if q["pos"] == p], True) for p in sorted({q["pos"] for q in P})}
    out["forced_range"] = [round(min(min(v["forced_clean"], v["forced_corrupt"]) for v in out["by_position"].values()), 4),
                           round(max(max(v["forced_clean"], v["forced_corrupt"]) for v in out["by_position"].values()), 4)]
    return out


if __name__ == "__main__":
    main()
