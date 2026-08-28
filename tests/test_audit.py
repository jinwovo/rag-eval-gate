"""Tests for auditing a published number (rag_eval_gate/audit.py).

This is the part of the tool that runs on someone else's results, from a table rather than
from data, so its claims have to be conservative in the right direction. The tests pin the
two that matter: the exact interval where the metric's support determines one, and the
bounds on how many queries can possibly have differed — which is what decides whether a
reported lift could ever have reached significance.

Run: `pytest`.
"""
from __future__ import annotations

import math
import unittest

from rag_eval_gate import audit, stats


class BinaryMetricTest(unittest.TestCase):

    def test_a_perfect_score_is_not_certainty(self):
        result = audit.audit_metric("Recall@5", 1.00, 10)
        self.assertTrue(result.binary)
        self.assertEqual(result.successes, 10)
        self.assertEqual(result.method, "exact binomial")
        self.assertAlmostEqual(result.lo, 0.025 ** 0.1, places=9)
        self.assertEqual(result.hi, 1.0)
        self.assertGreater(result.width, 0.30)

    def test_recall_is_inferred_binary_and_the_inference_is_stated(self):
        result = audit.audit_metric("Recall@5", 0.70, 10)
        self.assertTrue(result.binary)
        self.assertTrue(any("0/1" in note for note in result.notes))

    def test_a_mean_that_is_not_a_success_count_is_not_treated_as_one(self):
        # 0.95 x 10 = 9.5 answers; no set of ten 0/1 outcomes averages to that.
        result = audit.audit_metric("Recall@5", 0.95, 10)
        self.assertFalse(result.binary)
        self.assertEqual(result.method, "maximum-variance bound")

    def test_forcing_binary_on_an_impossible_mean_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            audit.audit_metric("Recall@5", 0.95, 10, binary=True)
        self.assertIn("multiple of 1/10", str(caught.exception))

    def test_matches_the_library_used_everywhere_else(self):
        for value, n in [(0.7, 10), (0.9, 10), (0.3, 1000)]:
            result = audit.audit_metric("Recall@5", value, n, binary=True)
            expected = stats.clopper_pearson(round(value * n), n, audit.ALPHA)
            self.assertAlmostEqual(result.lo, expected[0], places=12)
            self.assertAlmostEqual(result.hi, expected[1], places=12)


class GradedMetricTest(unittest.TestCase):

    def test_uses_the_widest_interval_the_mean_allows(self):
        # A [0, 1] variable with mean m has variance at most m(1-m), attained by a Bernoulli.
        result = audit.audit_metric("nDCG@10", 0.5, 100)
        half = stats.NormalDist().inv_cdf(0.975) * math.sqrt(0.25 / 100)
        self.assertAlmostEqual(result.hi - result.value, half, places=9)
        self.assertIn("widest", result.notes[0])

    def test_mrr_and_ndcg_are_never_inferred_binary(self):
        for metric in ("MRR@10", "nDCG@10", "map"):
            self.assertFalse(audit.audit_metric(metric, 0.8, 10).binary)

    def test_the_interval_stays_inside_the_unit_range(self):
        wide = audit.audit_metric("nDCG@10", 0.98, 5)
        self.assertGreaterEqual(wide.lo, 0.0)
        self.assertLessEqual(wide.hi, 1.0)

    def test_a_larger_sample_narrows_it(self):
        self.assertLess(audit.audit_metric("MRR@10", 0.6, 1000).width,
                        audit.audit_metric("MRR@10", 0.6, 50).width)

    def test_out_of_range_input_is_refused(self):
        for bad in (-0.1, 1.2):
            with self.assertRaises(ValueError):
                audit.audit_metric("MRR@10", bad, 10)
        with self.assertRaises(ValueError):
            audit.audit_metric("MRR@10", 0.5, 1)


class DifferingQueryBoundsTest(unittest.TestCase):
    """How many queries can have differed, given only two published means."""

    def test_a_perfect_score_determines_the_count(self):
        # 10/10 against 7/10: the winner cannot have lost any query, so the three the
        # baseline missed are exactly the ones that differ.
        k_min, k_max, determined = audit.differing_query_bounds(1.0, 0.7, 10, True)
        self.assertEqual((k_min, k_max), (3, 3))
        self.assertTrue(determined)

    def test_otherwise_the_count_is_only_bounded(self):
        k_min, k_max, determined = audit.differing_query_bounds(0.8, 0.7, 10, True)
        self.assertEqual((k_min, k_max), (1, 5))
        self.assertFalse(determined)

    def test_equal_means_still_allow_total_disagreement(self):
        self.assertEqual(audit.differing_query_bounds(0.5, 0.5, 10, True)[:2], (0, 10))

    def test_the_bounds_do_not_depend_on_which_system_is_named_first(self):
        self.assertEqual(audit.differing_query_bounds(0.9, 0.6, 20, True)[:2],
                         audit.differing_query_bounds(0.6, 0.9, 20, True)[:2])

    def test_a_graded_metric_is_bounded_by_the_delta(self):
        # Each differing query can move the mean by at most 1/n.
        k_min, k_max, determined = audit.differing_query_bounds(0.523, 0.498, 300, False)
        self.assertEqual(k_min, math.ceil(0.025 * 300))
        self.assertEqual(k_max, 300)
        self.assertFalse(determined)

    def test_the_bounds_are_achievable(self):
        # For every admissible k the counts must reconstruct both reported means.
        n, a, b = 10, 8, 7
        k_min, k_max, _ = audit.differing_query_bounds(a / n, b / n, n, True)
        for k in range(k_min, k_max + 1, 2):
            d1 = (k + (a - b)) // 2
            d2 = k - d1
            self.assertGreaterEqual(d1, 0)
            self.assertGreaterEqual(d2, 0)
            self.assertLessEqual(a - d1, n - k)       # both-correct count is feasible
            self.assertEqual((a - d1) + d1, a)
            self.assertEqual((a - d1) + d2, b)


class ComparisonTest(unittest.TestCase):

    def test_the_headline_audit_is_unresolvable(self):
        # Recall@5 1.00 vs 0.70 on ten queries: three differ, floor p = 0.25, and no
        # overlap of successes could have made it otherwise.
        result = audit.audit_comparison("Recall@5", 1.00, 0.70, 10)
        self.assertTrue(result.determined)
        self.assertEqual(result.k_min, 3)
        self.assertAlmostEqual(result.floor_p_worst, 0.25, places=12)
        self.assertFalse(result.resolvable)

    def test_a_lift_over_enough_queries_is_resolvable_in_principle(self):
        result = audit.audit_comparison("Recall@5", 0.94, 0.92, 1000)
        self.assertTrue(result.resolvable)
        self.assertLess(result.floor_p_best, 0.05)

    def test_an_undetermined_comparison_reports_both_ends(self):
        result = audit.audit_comparison("Recall@5", 0.8, 0.7, 10)
        self.assertFalse(result.determined)
        self.assertLess(result.floor_p_best, result.floor_p_worst)
        self.assertAlmostEqual(result.floor_p_worst, 1.0, places=12)      # k could be 1

    def test_the_paired_spread_uses_the_difference_variance_not_the_score_variance(self):
        # For 0/1 data the per-query differences are -1, 0 or +1, so Var(d) = k/n - delta^2.
        # Using the raw score variance instead would give a different, wrong sample size.
        result = audit.audit_comparison("Recall@5", 1.00, 0.70, 10)
        sd = math.sqrt(3 / 10 - 0.3 ** 2)
        self.assertEqual(result.queries_for_delta,
                         stats.required_queries(0.3, sd, audit.ALPHA, audit.POWER))

    def test_a_smaller_lift_needs_more_queries(self):
        big = audit.audit_comparison("nDCG@10", 0.60, 0.50, 300)
        small = audit.audit_comparison("nDCG@10", 0.51, 0.50, 300)
        self.assertLess(big.queries_for_delta, small.queries_for_delta)

    def test_out_of_range_baselines_are_refused(self):
        with self.assertRaises(ValueError):
            audit.audit_comparison("Recall@5", 0.9, 1.4, 10)


class RenderTest(unittest.TestCase):

    def test_an_unresolvable_comparison_says_so_unambiguously(self):
        text = audit.render(audit.audit_metric("Recall@5", 1.00, 10),
                            audit.audit_comparison("Recall@5", 1.00, 0.70, 10))
        self.assertIn("UNRESOLVABLE", text)
        self.assertIn("10/10 successes", text)
        self.assertIn("31 points wide", text)

    def test_a_resolvable_one_does_not_overclaim(self):
        text = audit.render(audit.audit_metric("Recall@100", 0.94, 1000),
                            audit.audit_comparison("Recall@100", 0.94, 0.92, 1000))
        self.assertIn("Resolvable in principle", text)
        # The point being made: a difference in means is not itself evidence.
        self.assertIn("needs the paired test", text)
        self.assertNotIn("UNRESOLVABLE", text)

    def test_a_metric_alone_renders_without_a_comparison(self):
        text = audit.render(audit.audit_metric("MRR@10", 0.95, 50), None)
        self.assertIn("MRR@10", text)
        self.assertNotIn("Claimed lift", text)

    def test_a_narrow_interval_is_not_editorialised(self):
        text = audit.render(audit.audit_metric("Recall@5", 0.9, 5000), None)
        self.assertNotIn("points wide", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
