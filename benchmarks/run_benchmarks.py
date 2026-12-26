"""Benchmarks for skipcorr-lab: 10 exact tables (Fraction, no Monte Carlo)."""

import time
from fractions import Fraction as F

from skipcorr.core import (budget_table, c_sweep, census, minimax_census,
                           pattern_census, selection_census, shape_table,
                           stale_census, ties_census, topic_census)


def fmt(x):
    return f"{float(x):.4f}"


def main():
    t0 = time.time()

    print("== 1. Census n=8 k=2, weights {1,2,4}, binary values "
          "(1,679,616 instances)")
    print("   columns: mean |err|  worse-than-none  overshoot")
    total, res, wins = census(8, 2, pairs=[("half_prior", "none")])
    for name, (mean, worse, over) in res.items():
        print(f"  {name:<16} {fmt(mean)}  {worse:>9}  {over:>9}")
    print(f"  half_prior beats none on {wins[('half_prior', 'none')]}"
          f"/{total} instances")

    print("== 2. Budget n=12: correction at k vs reading more tokens")
    print("   columns: none(k) half(k) none(k+1) none(2k) "
          "P(half<none(k+1)) P(half<none(2k))")
    total, means, wins = budget_table()
    for k in (1, 2, 3, 4, 6):
        n2k = fmt(means[("none", 2 * k)]) if 2 * k < 12 else "  -   "
        print(f"  k={k}  {fmt(means[('none', k)])}  {fmt(means[('half', k)])}"
              f"  {fmt(means[('none', k + 1)])}  {n2k}"
              f"  {wins[k][0] / total:.4f}  {wins[k][1] / total:.4f}")

    print("== 3. Score-value correlation regimes (n=8 k=2, value by rank)")
    pats = {"top_half1": [1, 1, 1, 1, 0, 0, 0, 0],
            "rank_linear": [F(8 - i, 8) for i in range(8)],
            "rank_rev": [F(i + 1, 8) for i in range(8)],
            "alternating": [1, 0, 1, 0, 1, 0, 1, 0],
            "tailonly": [0, 0, 1, 1, 1, 1, 1, 1],
            "all1": [1] * 8}
    print("   columns: none half_prior unw_kept full_prior "
          "w_oracle_prior half_v_oracle")
    for name, d in pattern_census(8, 2, pats).items():
        print(f"  {name:<14} " + "  ".join(
            fmt(d[m]) for m in ("none", "half_prior", "unw_kept",
                                "full_prior", "w_oracle_prior",
                                "half_v_oracle")))

    print("== 4. Weight shapes n=16 k=4 (deterministic, exact)")
    print("   columns: WT/(m*tau) none half full best_c best_err")
    for (sname, vname), d in shape_table().items():
        print(f"  {sname:<12} {vname:<12} {fmt(d['ratio'])}  {fmt(d['none'])}"
              f"  {fmt(d['half_prior'])}  {fmt(d['full_prior'])}"
              f"  {str(d['best_c']):>5}  {fmt(d['best_err'])}")

    print("== 5. Calibration c in W_est = c*m*tau (n=8 k=2 census)")
    cs = c_sweep()
    best = {}
    for wset, d in cs.items():
        berr, bc = min((v, c) for c, v in d.items() if c != "none")
        best[wset] = bc
        print(f"  weights {wset}: none {fmt(d['none'])}  c=1/2 "
              f"{fmt(d[F(1, 2)])}  best c={bc} err {fmt(berr)}")
    for src, bc in best.items():
        row = "  ".join(f"{dst}:{fmt(cs[dst][bc])}" for dst in cs)
        print(f"  c calibrated on {src} (c={bc}) applied: {row}")

    print("== 6. Selection quality n=6 k=2 (positions matter, 46,656 cases)")
    _, sel = selection_census()
    for name, mean in sel.items():
        print(f"  {name:<16} {fmt(mean)}")

    print("== 7. Minimax from decoder-visible info only (n=8 k=2)")
    _, mean, worst = minimax_census()
    print(f"  possible-output interval width: mean {fmt(mean['width'])}"
          f"  max {fmt(worst['width'])}")
    for name in ("none", "half_prior", "full_prior"):
        print(f"  {name:<12} mean err {fmt(mean[name + '_err'])}"
              f"  mean worst-case {fmt(mean[name + '_worst'])}"
              f"  max worst-case {fmt(worst[name + '_worst'])}")

    print("== 8. Ties at the threshold (n=8 k=2, conditional means)")
    for ties, (cnt, d) in ties_census().items():
        print(f"  tail ties={ties}  share {cnt / 1679616:.4f}"
              f"  none {fmt(d['none'])}  half {fmt(d['half_prior'])}"
              f"  full {fmt(d['full_prior'])}")

    print("== 9. Stale threshold: tau estimate off by factor f (n=8 k=2)")
    _, res, _ = stale_census()
    for name, (mean, worse, _) in res.items():
        if name.startswith("stale"):
            print(f"  {name:<12} {fmt(mean)}  worse-than-none {worse}")

    print("== 10. One-hot topic values, 3 topics (n=6 k=2, L1 error)")
    _, topic = topic_census()
    for name, mean in topic.items():
        print(f"  {name:<14} {fmt(mean)}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
