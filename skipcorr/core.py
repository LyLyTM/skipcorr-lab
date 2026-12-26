"""Exact model of one-token correction for sparse (top-k) attention.

Weights w_i > 0 are rational (think exp(score)), values v_i in [0, 1].
Dense output O = sum(w_i v_i) / sum(w_i).  A sparse decoder reads the
top-k tokens by weight; the remaining m = n - k tokens are "skipped".
It knows the kept tokens, the count m, and the cut threshold
tau = weakest kept weight, so every skipped weight is <= tau -- the
skipped tokens are a truncated remainder, not a random sample.

A correction token is a pair (W_est, v_est) appended to the kept set:
output = (S_K + W_est * v_est) / (W_K + W_est).  All arithmetic is
exact (Fraction / integer accumulation); censuses enumerate every
weight assignment (via multisets with multinomial multiplicity, valid
because values are assigned independently of rank) and every binary
value assignment.  No Monte Carlo anywhere.
"""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import factorial


# ---------------------------------------------------------------- basics

def ranked(w, v):
    """Sort tokens by weight descending, ties by original index."""
    idx = sorted(range(len(w)), key=lambda i: (-w[i], i))
    return tuple(w[i] for i in idx), tuple(v[i] for i in idx)


def dense_output(w, v):
    num = sum(wi * vi for wi, vi in zip(w, v))
    den = sum(w)
    return F(num, den) if isinstance(num, int) else num / den


def corrected_output(SK, WK, W_est, v_est):
    return (SK + W_est * v_est) / (WK + W_est)


class Ctx:
    """Sums for one ranked instance split at k."""

    __slots__ = ("n", "k", "m", "WK", "SK", "WT", "ST", "tau",
                 "sum_vK", "weakest_v", "w", "v")

    def __init__(self, w, v, k):
        self.w, self.v, self.n, self.k = w, v, len(w), k
        self.m = len(w) - k
        self.WK = sum(w[:k])
        self.SK = sum(w[i] * v[i] for i in range(k))
        self.WT = sum(w[k:])
        self.ST = sum(w[i] * v[i] for i in range(k, len(w)))
        self.tau = w[k - 1] if k else F(0)
        self.sum_vK = sum(v[:k])
        self.weakest_v = v[k - 1] if k else F(0)

    @property
    def dense(self):
        return F(self.SK + self.ST, self.WK + self.WT) if isinstance(self.SK,int) else (self.SK+self.ST)/(self.WK+self.WT)

    @property
    def kept(self):
        return F(self.SK, self.WK) if isinstance(self.SK,int) else self.SK/self.WK

    @property
    def tail_value(self):
        return (F(self.ST, self.WT) if isinstance(self.ST,int) else self.ST/self.WT) if self.WT else F(0)


def estimators(ctx):
    """Named correction tokens (W_est, v_est) from decoder-visible info.

    'oracle' / 'w_oracle_prior' / 'half_v_oracle' peek at the tail and
    exist only to decompose weight error vs value error.
    """
    m, tau, k = ctx.m, ctx.tau, ctx.k
    return {
        "none": (F(0), F(0)),
        "oracle": (F(ctx.WT), ctx.tail_value),
        "half_prior": (F(m * tau, 2), F(1, 2)),
        "full_prior": (F(m * tau), F(1, 2)),
        "quarter_prior": (F(m * tau, 4), F(1, 2)),
        "meanw_prior": (F(m * ctx.WK, k), F(1, 2)),
        "unw_kept": (F(m * tau, 2), F(ctx.sum_vK, k)),
        "weakest": (F(m * tau, 2), F(ctx.weakest_v)),
        "keptmean": (F(m * tau, 2), ctx.kept),
        "w_oracle_prior": (F(ctx.WT), F(1, 2)),
        "half_v_oracle": (F(m * tau, 2), ctx.tail_value),
    }


def err_num_den(SK, WK, ST, WT, W_est, v_est):
    """|corrected - dense| as an unreduced (num, den) pair of ints.

    SK, WK, ST, WT must be ints; W_est, v_est Fractions.
    """
    p, q = W_est.numerator, W_est.denominator
    r, s = v_est.numerator, v_est.denominator
    # corrected = (SK*q*s + p*r) / (s*(WK*q + p)); dense = (SK+ST)/(WK+WT)
    a = SK * q * s + p * r
    b = s * (WK * q + p)
    num = abs(a * (WK + WT) - (SK + ST) * b)
    den = b * (WK + WT)
    return num, den


def sign_num(SK, WK, ST, WT, W_est, v_est):
    """Sign of (corrected - dense) as -1/0/1, integer arithmetic."""
    p, q = W_est.numerator, W_est.denominator
    r, s = v_est.numerator, v_est.denominator
    a = SK * q * s + p * r
    b = s * (WK * q + p)
    d = a * (WK + WT) - (SK + ST) * b
    return (d > 0) - (d < 0)


class Acc:
    """Exact accumulator for weighted sums of unreduced rationals."""

    def __init__(self):
        self.by_den = defaultdict(int)
        self.worse = 0
        self.overshoot = 0

    def add(self, num, den, mult=1):
        if num:
            self.by_den[den] += num * mult

    def mean(self, total):
        return sum(F(num, den) for den, num in self.by_den.items()) / total


def weight_multisets(n, wset):
    """Yield (descending weight tuple, multinomial multiplicity)."""
    for asc in combinations_with_replacement(wset, n):
        w = tuple(reversed(asc))
        mult = factorial(n)
        for x in wset:
            mult //= factorial(w.count(x))
        yield w, mult


METHODS = ["none", "oracle", "half_prior", "full_prior", "quarter_prior",
           "meanw_prior", "unw_kept", "weakest", "keptmean",
           "w_oracle_prior", "half_v_oracle", "rand_scaled", "rand_single"]


def census(n, k, wset=(1, 2, 4), extra=(), pairs=(), methods=None):
    """Exact census: all weight assignments x all binary values.

    extra: iterable of (name, fn(ctx) -> (W_est, v_est)).
    pairs: iterable of (a, b); counts cases where err(a) < err(b).
    Returns (total, {name: (mean_err, worse_than_none, overshoot)},
             {(a, b): win_count}).
    """
    names = (METHODS if methods is None else list(methods)) + [name for name, _ in extra]
    accs = {name: Acc() for name in names}
    wins = {pair: 0 for pair in pairs}
    total = 0
    for w, mult in weight_multisets(n, wset):
        WK, WT, tau = sum(w[:k]), sum(w[k:]), w[k - 1]
        m = n - k
        if any(name in ("rand_scaled", "rand_single") for name in names):
            cases = [(v, mult) for v in product((0, 1), repeat=n)]
        else:
            # aggregate value assignments by the sums estimators use
            agg = {}
            for v in product((0, 1), repeat=n):
                key = (sum(w[i] * v[i] for i in range(k)),
                       sum(w[i] * v[i] for i in range(k, n)),
                       sum(v[:k]), v[k - 1])
                agg[key] = agg.get(key, 0) + 1
            cases = []
            for (SK, ST, svK, wv), cntv in agg.items():
                ctx0 = Ctx(w, (0,) * n, k)
                ctx0.SK, ctx0.ST, ctx0.sum_vK, ctx0.weakest_v = SK, ST, svK, wv
                cases.append((ctx0, mult * cntv))
            cases = [(c, mm) for c, mm in cases]
        for case, mult in cases:
            if isinstance(case, Ctx):
                ctx = case
            else:
                ctx = Ctx(w, case, k)
            est = estimators(ctx)
            for name, fn in extra:
                est[name] = fn(ctx)
            errs = {}
            none_sign = sign_num(ctx.SK, WK, ctx.ST, WT, F(0), F(0))
            for name in names:
                if name in ("rand_scaled", "rand_single"):
                    scale = m if name == "rand_scaled" else 1
                    num_den = [err_num_den(ctx.SK, WK, ctx.ST, WT,
                                           F(scale * w[j]), F(ctx.v[j]))
                               for j in range(k, n)]
                    # expected error over a uniform skipped token
                    acc = accs[name]
                    for num, den in num_den:
                        acc.add(num, den * m, mult)
                    # compare expectation with none exactly
                    exp_err = sum(F(num, den) for num, den in num_den) / m
                    errs[name] = exp_err
                    continue
                W_est, v_est = est[name]
                num, den = err_num_den(ctx.SK, WK, ctx.ST, WT, W_est, v_est)
                accs[name].add(num, den, mult)
                errs[name] = (num, den)
                if name != "none":
                    sg = sign_num(ctx.SK, WK, ctx.ST, WT, W_est, v_est)
                    if sg and none_sign and sg != none_sign:
                        accs[name].overshoot += mult
            nnum, nden = errs["none"]
            for name in names:
                if name == "none":
                    continue
                e = errs[name]
                if isinstance(e, F):
                    if e * nden > nnum:
                        accs[name].worse += mult
                elif e[0] * nden > nnum * e[1]:
                    accs[name].worse += mult
            for a, b in pairs:
                ea, eb = errs[a], errs[b]
                fa = ea if isinstance(ea, F) else F(ea[0], ea[1])
                fb = eb if isinstance(eb, F) else F(eb[0], eb[1])
                if fa < fb:
                    wins[(a, b)] += mult
            total += mult
    out = {name: (accs[name].mean(total), accs[name].worse,
                  accs[name].overshoot) for name in names}
    return total, out, wins


def brute_census(n, k, wset=(1, 2, 4)):
    """Reference census over raw assignments (for validating census())."""
    tot = defaultdict(F)
    cnt = 0
    for w in product(wset, repeat=n):
        for v in product((0, 1), repeat=n):
            rw, rv = ranked(w, v)
            ctx = Ctx(rw, rv, k)
            for name, (W_est, v_est) in estimators(ctx).items():
                tot[name] += abs(corrected_output(ctx.SK, ctx.WK, W_est, v_est)
                                 - ctx.dense)
            cnt += 1
    return cnt, {name: tot[name] / cnt for name in tot}


# ------------------------------------------------------- pattern / shapes

def pattern_census(n, k, patterns, wset=(1, 2, 4)):
    """Values fixed by rank (score-value correlation regimes)."""
    out = {}
    for pname, v in patterns.items():
        tot = defaultdict(F)
        cnt = 0
        for w, mult in weight_multisets(n, wset):
            ctx = Ctx(w, tuple(v), k)
            for name, (W_est, v_est) in estimators(ctx).items():
                tot[name] += mult * abs(
                    corrected_output(ctx.SK, ctx.WK, W_est, v_est) - ctx.dense)
            cnt += mult
        out[pname] = {name: tot[name] / cnt for name in tot}
    return out


def shapes(n=16):
    return {
        "uniform": [F(1)] * n,
        "geom_r1/2": [F(1, 2) ** i for i in range(n)],
        "geom_r4/5": [F(4, 5) ** i for i in range(n)],
        "geom_r9/10": [F(9, 10) ** i for i in range(n)],
        "zipf": [F(1, i + 1) for i in range(n)],
        "spike": [F(16)] + [F(1)] * (n - 1),
        "twopoint": [F(4)] * 4 + [F(1)] * (n - 4),
        "cliff": [F(8)] * 4 + [F(1, 8)] * (n - 4),
    }


def shape_table(k=4):
    """Per shape: true tail ratio WT/(m*tau), errors, best c on a grid."""
    rows = {}
    for sname, w in shapes().items():
        n = len(w)
        for vname, v in (("ranklin", [F(n - i, n) for i in range(n)]),
                         ("alternating", [F(1) if i % 2 == 0 else F(0)
                                          for i in range(n)])):
            ctx = Ctx(tuple(w), tuple(v), k)
            est = estimators(ctx)
            errs = {name: abs(corrected_output(ctx.SK, ctx.WK, We, ve)
                              - ctx.dense)
                    for name, (We, ve) in est.items()}
            grid = [(abs(corrected_output(ctx.SK, ctx.WK,
                                           F(i, 16) * ctx.m * ctx.tau, F(1, 2))
                         - ctx.dense), F(i, 16)) for i in range(33)]
            best_err, best_c = min(grid)
            rows[(sname, vname)] = {
                "ratio": ctx.WT / (ctx.m * ctx.tau),
                "none": errs["none"], "half_prior": errs["half_prior"],
                "full_prior": errs["full_prior"],
                "best_c": best_c, "best_err": best_err,
            }
    return rows


# ------------------------------------------------------------- selection

def selection_census(n=6, k=2, wset=(1, 2, 4)):
    """Exact top-k vs near-miss swap vs page (block) vs random subset.

    Positions matter here, so this enumerates raw assignments.
    Correction for any kept set K: W_est = (n-|K|)*min(w_K)/2, v=1/2.
    """
    names = ["exact_none", "exact_corr", "swap_none", "swap_corr",
             "page_none", "page_corr", "rand_none", "exact_k1_none",
             "exact_2k_none"]
    accs = {name: Acc() for name in names}
    total = 0
    pages = [(i, i + 1) for i in range(0, n, 2)]

    def add(name, w, v, K, corr):
        WK = sum(w[i] for i in K)
        SK = sum(w[i] * v[i] for i in K)
        WT = sum(w) - WK
        ST = sum(a * b for a, b in zip(w, v)) - SK
        if corr:
            W_est = F((n - len(K)) * min(w[i] for i in K), 2)
            num, den = err_num_den(SK, WK, ST, WT, W_est, F(1, 2))
        else:
            num, den = err_num_den(SK, WK, ST, WT, F(0), F(0))
        accs[name].add(num, den)
        return num, den

    for w in product(wset, repeat=n):
        order = sorted(range(n), key=lambda i: (-w[i], i))
        page = max(pages, key=lambda p: (sum(w[i] for i in p), -p[0]))
        subsets = list(combinations(range(n), k))
        for v in product((0, 1), repeat=n):
            add("exact_none", w, v, order[:k], False)
            add("exact_corr", w, v, order[:k], True)
            swap = [order[0], order[k]] if k == 2 else order[:k - 1] + [order[k]]
            add("swap_none", w, v, swap, False)
            add("swap_corr", w, v, swap, True)
            add("page_none", w, v, list(page), False)
            add("page_corr", w, v, list(page), True)
            add("exact_k1_none", w, v, order[:k + 1], False)
            add("exact_2k_none", w, v, order[:2 * k], False)
            for sub in subsets:
                WK = sum(w[i] for i in sub)
                SK = sum(w[i] * v[i] for i in sub)
                WT = sum(w) - WK
                ST = sum(a * b for a, b in zip(w, v)) - SK
                num, den = err_num_den(SK, WK, ST, WT, F(0), F(0))
                accs["rand_none"].add(num, den * len(subsets))
            total += 1
    return total, {name: accs[name].mean(total) for name in names}


# ------------------------------------------------- minimax / ties / stale

def minimax_census(n=8, k=2, wset=(1, 2, 4)):
    """What the decoder can guarantee knowing only (kept, m, tau).

    Tail weight in [0, m*tau], tail value in [0, 1], so dense output
    lies in [SK/(WK+m*tau), (SK+m*tau)/(WK+m*tau)].  full_prior is
    exactly the midpoint; half_prior trades worst case for mean.
    """
    tot = defaultdict(F)
    worst = defaultdict(F)
    cnt = 0
    for w, mult in weight_multisets(n, wset):
        for v in product((0, 1), repeat=n):
            ctx = Ctx(w, v, k)
            cap = ctx.m * ctx.tau
            lo = F(ctx.SK, ctx.WK + cap)
            hi = F(ctx.SK + cap, ctx.WK + cap)
            width = hi - lo
            est = estimators(ctx)
            vals = {"width": width}
            for name in ("none", "half_prior", "full_prior"):
                We, ve = est[name]
                out = corrected_output(ctx.SK, ctx.WK, We, ve)
                vals[name + "_worst"] = max(abs(out - lo), abs(out - hi))
                vals[name + "_err"] = abs(out - ctx.dense)
            for key, val in vals.items():
                tot[key] += mult * val
                if val > worst[key]:
                    worst[key] = val
            cnt += mult
    return cnt, {key: tot[key] / cnt for key in tot}, dict(worst)


def ties_census(n=8, k=2, wset=(1, 2, 4)):
    """Condition on how many skipped tokens tie at the threshold."""
    agg = defaultdict(lambda: [0, defaultdict(F)])
    for w, mult in weight_multisets(n, wset):
        ties = sum(1 for x in w[k:] if x == w[k - 1])
        for v in product((0, 1), repeat=n):
            ctx = Ctx(w, v, k)
            est = estimators(ctx)
            agg[ties][0] += mult
            for name in ("none", "half_prior", "full_prior"):
                We, ve = est[name]
                agg[ties][1][name] += mult * abs(
                    corrected_output(ctx.SK, ctx.WK, We, ve) - ctx.dense)
    return {t: (cnt, {name: s / cnt for name, s in sums.items()})
            for t, (cnt, sums) in sorted(agg.items())}


def stale_census(n=8, k=2, wset=(1, 2, 4),
                 factors=(F(1, 4), F(1, 2), F(1), F(2), F(4))):
    """Threshold estimate off by a factor (stale index / drift)."""
    extra = [(f"stale_{f}", (lambda f: lambda ctx:
              (F(ctx.m * ctx.tau, 2) * f, F(1, 2)))(f)) for f in factors]
    return census(n, k, wset, extra=extra)


def c_sweep(n=8, k=2, wsets=((1, 2, 3), (1, 2, 4), (1, 3, 9)),
            grid=tuple(F(i, 16) for i in range(25))):
    """Mean error of W_est = c*m*tau, v_est = 1/2, per weight family."""
    out = {}
    for wset in wsets:
        extra = [(f"c_{c}", (lambda c: lambda ctx:
                  (c * ctx.m * ctx.tau, F(1, 2)))(c)) for c in grid]
        _, res, _ = census(n, k, wset, extra=extra)
        out[wset] = {c: res[f"c_{c}"][0] for c in grid}
        out[wset]["none"] = res["none"][0]
    return out


# ----------------------------------------------------------------- topics

def topic_census(n=6, k=2, wset=(1, 2, 4), topics=3):
    """One-hot values in `topics` dims; error = L1 distance of outputs."""
    names = ["none", "half_prior", "full_prior", "half_unw", "oracle"]
    tot = defaultdict(F)
    cnt = 0
    for w, mult in weight_multisets(n, wset):
        WK, WT, tau, m = sum(w[:k]), sum(w[k:]), w[k - 1], n - k
        for assign in product(range(topics), repeat=n):
            SK = [sum(w[i] for i in range(k) if assign[i] == t)
                  for t in range(topics)]
            ST = [sum(w[i] for i in range(k, n) if assign[i] == t)
                  for t in range(topics)]
            dense = [F(SK[t] + ST[t], WK + WT) for t in range(topics)]
            freq = [F(sum(1 for i in range(k) if assign[i] == t), k)
                    for t in range(topics)]
            cand = {
                "none": (F(0), [F(0)] * topics),
                "half_prior": (F(m * tau, 2), [F(1, topics)] * topics),
                "full_prior": (F(m * tau), [F(1, topics)] * topics),
                "half_unw": (F(m * tau, 2), freq),
                "oracle": (F(WT), [F(ST[t], WT) if WT else F(0)
                                   for t in range(topics)]),
            }
            for name, (We, ve) in cand.items():
                err = sum(abs((F(SK[t], 1) + We * ve[t]) / (WK + We)
                              - dense[t]) for t in range(topics))
                tot[name] += mult * err
            cnt += mult
    return cnt, {name: tot[name] / cnt for name in names}


def budget_table(n=12, ks=(1, 2, 3, 4, 6), wset=(1, 2, 4)):
    """Mean error by read budget k, plus per-case win counts.

    For each k: none(k), half_prior(k), and how often half_prior(k)
    beats none(k+1) and none(2k) on the same instance.
    """
    accs = {}
    wins = {}
    total = 0
    for k in ks:
        accs[("none", k)] = Acc()
        accs[("half", k)] = Acc()
        wins[k] = [0, 0]
    extra_ks = sorted({k + 1 for k in ks} | {2 * k for k in ks if 2 * k < n})
    for k in extra_ks:
        accs.setdefault(("none", k), Acc())
    all_ks = sorted({*ks, *extra_ks})
    for w, mult in weight_multisets(n, wset):
        Wtot = sum(w)
        prefW = [0]
        for x in w:
            prefW.append(prefW[-1] + x)
        for v in product((0, 1), repeat=n):
            prefS = [0]
            for i in range(n):
                prefS.append(prefS[-1] + w[i] * v[i])
            Stot = prefS[n]
            errs = {}
            for k in all_ks:
                WK, SK = prefW[k], prefS[k]
                WT, ST = Wtot - WK, Stot - SK
                num, den = err_num_den(SK, WK, ST, WT, F(0), F(0))
                accs[("none", k)].add(num, den, mult)
                errs[("none", k)] = (num, den)
                if k in ks:
                    num, den = err_num_den(SK, WK, ST, WT,
                                           F((n - k) * w[k - 1], 2), F(1, 2))
                    accs[("half", k)].add(num, den, mult)
                    errs[("half", k)] = (num, den)
            for k in ks:
                hn, hd = errs[("half", k)]
                nn, nd = errs[("none", k + 1)]
                if hn * nd < nn * hd:
                    wins[k][0] += mult
                if 2 * k < n:
                    nn, nd = errs[("none", 2 * k)]
                    if hn * nd < nn * hd:
                        wins[k][1] += mult
            total += mult
    means = {key: acc.mean(total) for key, acc in accs.items()}
    return total, means, wins
