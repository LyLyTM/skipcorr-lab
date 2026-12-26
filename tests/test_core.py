import unittest
from fractions import Fraction as F
from itertools import product

from skipcorr.core import (Ctx, budget_table, census, corrected_output,
                           dense_output, estimators, minimax_census,
                           pattern_census, ranked, selection_census,
                           shape_table, stale_census, ties_census,
                           topic_census, brute_census)


class TestIdentities(unittest.TestCase):
    def test_oracle_token_is_exact(self):
        for w in product((1, 2, 4), repeat=5):
            for v in product((0, 1), repeat=5):
                rw, rv = ranked(w, v)
                ctx = Ctx(rw, rv, 2)
                We, ve = estimators(ctx)["oracle"]
                self.assertEqual(
                    corrected_output(ctx.SK, ctx.WK, We, ve), ctx.dense)

    def test_keptmean_value_makes_correction_a_noop(self):
        # v_est = kept output => output unchanged for ANY weight estimate
        for w in product((1, 2, 4), repeat=5):
            for v in product((0, 1), repeat=5):
                rw, rv = ranked(w, v)
                ctx = Ctx(rw, rv, 2)
                for We in (F(0), F(1, 3), F(7), F(1000)):
                    self.assertEqual(
                        corrected_output(ctx.SK, ctx.WK, We, ctx.kept),
                        ctx.kept)

    def test_decomposition_identity(self):
        # dense - kept = tail_mass_share * (tail_value - kept)
        for w in product((1, 3), repeat=6):
            for v in product((0, 1), repeat=6):
                rw, rv = ranked(w, v)
                ctx = Ctx(rw, rv, 3)
                share = F(ctx.WT, ctx.WK + ctx.WT)
                self.assertEqual(ctx.dense - ctx.kept,
                                 share * (ctx.tail_value - ctx.kept))

    def test_full_prior_is_interval_midpoint(self):
        for w in product((1, 2, 4), repeat=5):
            for v in product((0, 1), repeat=5):
                rw, rv = ranked(w, v)
                ctx = Ctx(rw, rv, 2)
                cap = ctx.m * ctx.tau
                lo = F(ctx.SK, ctx.WK + cap)
                hi = F(ctx.SK + cap, ctx.WK + cap)
                We, ve = estimators(ctx)["full_prior"]
                self.assertEqual(
                    corrected_output(ctx.SK, ctx.WK, We, ve), (lo + hi) / 2)
                # dense output always inside the interval
                self.assertLessEqual(lo, ctx.dense)
                self.assertLessEqual(ctx.dense, hi)

    def test_all_tied_full_prior_weight_exact(self):
        ctx = Ctx((2, 2, 2, 2, 2), (1, 0, 1, 0, 1), 2)
        We, _ = estimators(ctx)["full_prior"]
        self.assertEqual(We, ctx.WT)

    def test_ranked_sorts_descending(self):
        rw, rv = ranked((1, 4, 2), (0, 1, 1))
        self.assertEqual(rw, (4, 2, 1))
        self.assertEqual(rv, (1, 1, 0))
        self.assertEqual(dense_output(rw, rv), F(6, 7))


class TestCensus(unittest.TestCase):
    def test_weighted_census_matches_brute(self):
        cnt, brute = brute_census(5, 2)
        total, res, _ = census(5, 2)
        self.assertEqual(total, cnt)
        for name, mean in brute.items():
            self.assertEqual(res[name][0], mean)

    def test_census_headline_ordering(self):
        _, res, wins = census(8, 2, pairs=[("half_prior", "none")])
        self.assertEqual(res["oracle"][0], 0)
        self.assertEqual(res["keptmean"][0], res["none"][0])
        self.assertLess(res["half_prior"][0], res["none"][0])
        self.assertLess(res["half_v_oracle"][0], res["w_oracle_prior"][0])
        # random skipped token, scaled up, is worse than no correction
        self.assertGreater(res["rand_scaled"][0], res["none"][0])
        self.assertGreater(res["weakest"][0], res["none"][0])
        # correction still hurts on a visible minority of instances
        self.assertGreater(res["half_prior"][1], 0)
        self.assertGreater(wins[("half_prior", "none")], 0)

    def test_budget_correction_vs_reading_more(self):
        total, means, wins = budget_table()
        # mean: half(k) beats none(k+1) at every k tested, but its
        # per-instance win share falls below 1/2 by k=6; vs none(2k)
        # it wins in mean at k=1,2 but loses from k=3 on
        for k in (1, 2, 3, 4, 6):
            self.assertLess(means[("half", k)], means[("none", k + 1)])
        self.assertLess(wins[6][0] * 2, total)
        self.assertLess(means[("half", 2)], means[("none", 4)])
        for k in (3, 4):
            self.assertGreater(means[("half", k)], means[("none", 2 * k)])
            self.assertGreater(wins[k][1], 0)  # but wins sometimes

    def test_patterns(self):
        pats = {"all1": [1] * 8,
                "rank_linear": [F(8 - i, 8) for i in range(8)]}
        out = pattern_census(8, 2, pats)
        # constant values: none is exact, prior correction only hurts,
        # unw_kept recovers the constant
        self.assertEqual(out["all1"]["none"], 0)
        self.assertGreater(out["all1"]["half_prior"], 0)
        self.assertEqual(out["all1"]["unw_kept"], 0)
        self.assertLess(out["rank_linear"]["half_prior"],
                        out["rank_linear"]["none"] / 4)

    def test_shapes_cliff_and_uniform(self):
        rows = shape_table()
        cliff = rows[("cliff", "ranklin")]
        # tail mass ~0 but threshold is high: half_prior is catastrophic
        self.assertGreater(cliff["half_prior"], 5 * cliff["none"])
        self.assertEqual(cliff["best_c"], 0)
        uni = rows[("uniform", "ranklin")]
        self.assertEqual(uni["ratio"], 1)
        self.assertLess(uni["full_prior"], uni["half_prior"])

    def test_selection(self):
        _, sel = selection_census()
        self.assertLess(sel["exact_none"], sel["swap_none"])
        self.assertLess(sel["swap_none"], sel["page_none"])
        self.assertLess(sel["page_none"], sel["rand_none"])
        # correction helps every selection rule; in this toy census
        # even page selection + correction beats exact selection
        # without correction (selection quality alone is not enough)
        self.assertLess(sel["exact_corr"], sel["exact_none"])
        self.assertLess(sel["page_corr"], sel["page_none"])
        self.assertLess(sel["page_corr"], sel["exact_none"])
        self.assertLess(sel["exact_2k_none"], sel["exact_corr"])

    def test_minimax(self):
        _, mean, worst = minimax_census()
        self.assertLess(mean["full_prior_worst"], mean["half_prior_worst"])
        self.assertLess(mean["half_prior_err"], mean["full_prior_err"])
        self.assertEqual(worst["full_prior_worst"], worst["width"] / 2)

    def test_ties_shift_optimum_toward_full(self):
        ties = ties_census()
        self.assertLess(ties[0][1]["half_prior"], ties[0][1]["full_prior"])
        top = max(ties)
        self.assertLess(ties[top][1]["full_prior"], ties[top][1]["half_prior"])

    def test_stale_factor_one_is_half_prior(self):
        _, res, _ = stale_census()
        self.assertEqual(res["stale_1"][0], res["half_prior"][0])
        self.assertLess(res["stale_1"][0], res["stale_1/4"][0])
        self.assertLess(res["stale_1"][0], res["stale_4"][0])

    def test_topics(self):
        _, topic = topic_census()
        self.assertEqual(topic["oracle"], 0)
        self.assertLess(topic["half_prior"], topic["none"])
        self.assertLess(topic["half_prior"], topic["half_unw"])


if __name__ == "__main__":
    unittest.main()
