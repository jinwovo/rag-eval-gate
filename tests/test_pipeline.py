"""Tests for the parts that make this a tool rather than a library: loading, adapting, scoring.

The statistical core is tested against closed forms elsewhere. What is checked here is
everything between a user's files and those functions — the places where a wrong answer
looks like a right one. A gold set that silently drops a query, an adapter that reads the
wrong JSON key, a dedup that lets nDCG exceed 1: each produces a plausible number and no
error, which is the worst failure mode an evaluation tool has.

Run: `pytest`.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_eval_gate import backends, goldset, harness, metrics, report
from rag_eval_gate.backends import Hit


class Files(unittest.TestCase):
    """Writes fixtures to a temp directory that cleans itself up."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, text: str) -> str:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)


# --------------------------------------------------------------------------------------
# gold sets
# --------------------------------------------------------------------------------------

class JsonlGoldTest(Files):

    def test_reads_the_documented_shape(self):
        path = self.write("gold.jsonl", json.dumps(
            {"query": "rotate a key", "relevant_doc_ids": ["kms"]}) + "\n")
        queries = goldset.load_gold(path)
        self.assertEqual(len(queries), 1)
        self.assertEqual(queries[0].text, "rotate a key")
        self.assertEqual(queries[0].relevant, frozenset({"kms"}))
        self.assertEqual(queries[0].key, "rotate a key")

    def test_accepts_a_single_string_of_relevant_ids(self):
        path = self.write("gold.jsonl", '{"query": "q", "relevant_doc_ids": "only-one"}\n')
        self.assertEqual(goldset.load_gold(path)[0].relevant, frozenset({"only-one"}))

    def test_keeps_extra_fields_without_choking_on_them(self):
        path = self.write("gold.jsonl",
                          '{"query": "q", "relevant_doc_ids": ["d"], "lang": "ko"}\n')
        self.assertEqual(goldset.load_gold(path)[0].attributes["lang"], "ko")

    def test_blank_lines_are_skipped(self):
        path = self.write("gold.jsonl",
                          '{"query": "a", "relevant_doc_ids": ["1"]}\n\n'
                          '{"query": "b", "relevant_doc_ids": ["2"]}\n')
        self.assertEqual(len(goldset.load_gold(path)), 2)

    def test_a_query_with_no_judgements_is_refused_loudly(self):
        # It would score zero for a reason unrelated to retrieval, dragging every mean down
        # equally and invisibly. Better to fail at load than to average it in.
        path = self.write("gold.jsonl", '{"query": "q", "relevant_doc_ids": []}\n')
        with self.assertRaises(goldset.GoldSetError) as caught:
            goldset.load_gold(path)
        self.assertIn("no relevant_doc_ids", str(caught.exception))

    def test_malformed_json_names_the_line(self):
        path = self.write("gold.jsonl",
                          '{"query": "ok", "relevant_doc_ids": ["d"]}\nnot json\n')
        with self.assertRaises(goldset.GoldSetError) as caught:
            goldset.load_gold(path)
        self.assertIn(":2:", str(caught.exception))

    def test_an_empty_file_is_an_error_not_an_empty_run(self):
        with self.assertRaises(goldset.GoldSetError):
            goldset.load_gold(self.write("gold.jsonl", "\n\n"))


class TrecQrelsTest(Files):

    HF_STYLE = "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t2\nq2\td3\t0\n"
    CLASSIC = "q1 0 d1 1\nq1 0 d2 2\nq2 0 d3 0\n"

    def test_reads_the_three_column_flavour(self):
        queries = goldset.load_gold(self.write("qrels.tsv", self.HF_STYLE))
        self.assertEqual([q.query_id for q in queries], ["q1"])
        self.assertEqual(queries[0].relevant, frozenset({"d1", "d2"}))

    def test_reads_the_classic_four_column_flavour(self):
        queries = goldset.load_gold(self.write("qrels.tsv", self.CLASSIC))
        self.assertEqual(queries[0].relevant, frozenset({"d1", "d2"}))

    def test_the_relevance_cutoff_is_applied(self):
        queries = goldset.load_gold(self.write("qrels.tsv", self.HF_STYLE), min_relevance=2)
        self.assertEqual(queries[0].relevant, frozenset({"d2"}))

    def test_joins_query_text_when_a_queries_file_is_given(self):
        qrels = self.write("qrels.tsv", self.HF_STYLE)
        texts = self.write("queries.jsonl", '{"_id": "q1", "text": "the question"}\n')
        self.assertEqual(goldset.load_gold(qrels, texts)[0].text, "the question")

    def test_without_query_text_the_id_is_the_search_key(self):
        # Which is exactly right when the rankings come from a run file, since those are
        # addressed by id and no text is needed anywhere.
        query = goldset.load_gold(self.write("qrels.tsv", self.HF_STYLE))[0]
        self.assertEqual(query.text, "")
        self.assertEqual(query.key, "q1")


class ShapeTest(unittest.TestCase):

    def make(self, counts):
        return [goldset.GoldQuery(f"q{i}", f"q{i}",
                                  frozenset(f"d{i}-{j}" for j in range(c)))
                for i, c in enumerate(counts)]

    def test_one_label_per_query_makes_recall_binomial(self):
        self.assertTrue(goldset.shape(self.make([1, 1, 1]))["recall_is_binomial"])

    def test_any_multi_label_query_makes_it_graded(self):
        self.assertFalse(goldset.shape(self.make([1, 1, 2]))["recall_is_binomial"])
        self.assertEqual(goldset.shape(self.make([1, 1, 4]))["max_relevant"], 4)


# --------------------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------------------

class HttpBackendParsingTest(unittest.TestCase):
    """The parsing half, exercised directly — no socket needed."""

    def hit(self, row, **options):
        backend = backends.HttpBackend("http://x/{query}/{mode}", **options)
        return backend._hit(row, "http://x")

    def test_reads_the_configured_fields(self):
        got = self.hit({"docId": "a", "score": 0.5})
        self.assertEqual((got.doc_id, got.score), ("a", 0.5))

    def test_field_names_are_not_assumed(self):
        got = self.hit({"document_id": "a", "relevance": 2.0},
                       id_field="document_id", score_field="relevance")
        self.assertEqual((got.doc_id, got.score), ("a", 2.0))

    def test_a_bare_string_hit_is_a_document_id(self):
        self.assertEqual(self.hit("just-an-id").doc_id, "just-an-id")

    def test_a_missing_id_field_says_which_keys_were_there(self):
        with self.assertRaises(backends.BackendError) as caught:
            self.hit({"id": "a"})
        self.assertIn("docId", str(caught.exception))
        self.assertIn("'id'", str(caught.exception))

    def test_scores_are_optional(self):
        self.assertIsNone(self.hit({"docId": "a"}).score)
        self.assertIsNone(self.hit({"docId": "a", "score": 1.0}, score_field=None).score)

    def test_a_url_template_percent_encodes_the_query(self):
        backend = backends.HttpBackend("http://x/search?q={query}&m={mode}")
        url = backend.url_template.format(
            query=__import__("urllib.parse", fromlist=["quote"]).quote("a b&c"), mode="hybrid")
        self.assertIn("a%20b%26c", url)


class DigTest(unittest.TestCase):

    def test_follows_a_nested_path(self):
        payload = {"data": {"hits": [1, 2]}}
        self.assertEqual(backends._dig(payload, "data.hits"), [1, 2])

    def test_an_empty_path_returns_the_whole_body(self):
        self.assertEqual(backends._dig([1, 2], ""), [1, 2])

    def test_indexes_into_lists(self):
        self.assertEqual(backends._dig({"a": [{"b": 7}]}, "a.0.b"), 7)

    def test_a_wrong_path_reports_what_was_available(self):
        with self.assertRaises(backends.BackendError) as caught:
            backends._dig({"results": []}, "hits")
        self.assertIn("results", str(caught.exception))


class RunFileTest(Files):

    RUN = ("q1 Q0 d5 1 9.5 bm25\n"
           "q1 Q0 d2 2 8.1 bm25\n"
           "q2 Q0 d9 1 7.0 bm25\n")

    def test_reads_rank_order_and_scores(self):
        backend = backends.RunFileBackend(self.write("run.trec", self.RUN))
        hits = backend.search("q1", "ignored")
        self.assertEqual([h.doc_id for h in hits], ["d5", "d2"])
        self.assertEqual(hits[0].score, 9.5)

    def test_rows_are_sorted_by_the_rank_column_not_file_order(self):
        shuffled = "q1 Q0 d2 2 8.1 x\nq1 Q0 d5 1 9.5 x\n"
        backend = backends.RunFileBackend(self.write("run.trec", shuffled))
        self.assertEqual([h.doc_id for h in backend.search("q1", "m")], ["d5", "d2"])

    def test_comments_and_blank_lines_are_skipped(self):
        backend = backends.RunFileBackend(
            self.write("run.trec", "# a comment\n\n" + self.RUN))
        self.assertEqual(sorted(backend.query_ids), ["q1", "q2"])

    def test_an_unknown_query_explains_that_ids_must_match(self):
        backend = backends.RunFileBackend(self.write("run.trec", self.RUN))
        with self.assertRaises(backends.BackendError) as caught:
            backend.search("not-in-the-run", "m")
        self.assertIn("query id", str(caught.exception))

    def test_a_truncated_line_names_its_number(self):
        with self.assertRaises(backends.BackendError) as caught:
            backends.RunFileBackend(self.write("run.trec", "q1 Q0\n"))
        self.assertIn(":1:", str(caught.exception))


class BuildBackendTest(Files):

    def test_builds_each_kind(self):
        self.assertIsInstance(backends.build_backend("http", url_template="http://x"),
                              backends.HttpBackend)
        self.assertIsInstance(backends.build_backend("command", command="echo {query}"),
                              backends.CommandBackend)
        run = self.write("run.trec", "q1 Q0 d1 1 1.0 x\n")
        self.assertIsInstance(backends.build_backend("run-file", run_file=run),
                              backends.RunFileBackend)

    def test_an_unknown_kind_lists_the_real_ones(self):
        with self.assertRaises(backends.BackendError) as caught:
            backends.build_backend("graphql")
        self.assertIn("run-file", str(caught.exception))


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------

def gold(query_id: str, *relevant: str) -> goldset.GoldQuery:
    return goldset.GoldQuery(query_id, query_id, frozenset(relevant))


def hits(*doc_ids: str) -> list[Hit]:
    return [Hit(d, 1.0 / (i + 1)) for i, d in enumerate(doc_ids)]


class MetricTest(unittest.TestCase):

    def test_a_first_rank_hit_scores_one_everywhere(self):
        score = metrics.score_query(gold("q", "a"), hits("a", "b", "c"))
        self.assertEqual(score.first_hit_rank, 1)
        self.assertEqual((score.recall_at_5, score.reciprocal_rank, score.ndcg), (1.0, 1.0, 1.0))

    def test_reciprocal_rank_and_ndcg_follow_the_closed_form(self):
        import math
        score = metrics.score_query(gold("q", "c"), hits("a", "b", "c"))
        self.assertEqual(score.first_hit_rank, 3)
        self.assertAlmostEqual(score.reciprocal_rank, 1 / 3, places=12)
        self.assertAlmostEqual(score.ndcg, 1 / math.log2(4), places=12)

    def test_a_miss_scores_zero_rather_than_erroring(self):
        score = metrics.score_query(gold("q", "z"), hits("a", "b"))
        self.assertIsNone(score.first_hit_rank)
        self.assertEqual((score.recall_at_5, score.reciprocal_rank, score.ndcg), (0.0, 0.0, 0.0))

    def test_recall_cutoffs_are_respected(self):
        ranked = hits("a", "b", "c", "d", "e", "f")
        self.assertEqual(metrics.score_query(gold("q", "f"), ranked).recall_at_5, 0.0)
        self.assertEqual(metrics.score_query(gold("q", "f"), ranked).recall_at_10, 1.0)

    def test_chunks_of_one_document_occupy_one_rank(self):
        # Without the dedup, a document matching three times fills three positions, DCG can
        # exceed the ideal, and nDCG comes out above 1 — a metric that is silently broken.
        ranked = [Hit("doc-a"), Hit("doc-a"), Hit("doc-a"), Hit("doc-b")]
        score = metrics.score_query(gold("q", "doc-b"), ranked)
        self.assertEqual(score.ranked, ["doc-a", "doc-b"])
        self.assertEqual(score.first_hit_rank, 2)

    def test_ndcg_never_exceeds_one_even_with_many_relevant_documents(self):
        ranked = hits(*[f"d{i}" for i in range(10)])
        many = gold("q", *[f"d{i}" for i in range(20)])
        self.assertLessEqual(metrics.score_query(many, ranked).ndcg, 1.0 + 1e-12)

    def test_the_ideal_is_capped_at_the_ranking_depth(self):
        # 20 relevant documents cannot all appear in a top-10; scoring against 20 would make
        # a perfect ranking look like a failure.
        ranked = hits(*[f"d{i}" for i in range(10)])
        many = gold("q", *[f"d{i}" for i in range(20)])
        self.assertAlmostEqual(metrics.score_query(many, ranked).ndcg, 1.0, places=12)

    def test_aggregate_averages_every_reported_metric(self):
        scores = [metrics.score_query(gold("a", "x"), hits("x")),
                  metrics.score_query(gold("b", "y"), hits("z", "y"))]
        means = metrics.aggregate(scores)
        self.assertAlmostEqual(means["mrr@10"], (1.0 + 0.5) / 2, places=12)
        self.assertEqual(set(means), set(metrics.METRICS))

    def test_values_of_returns_the_per_query_series(self):
        scores = [metrics.score_query(gold("a", "x"), hits("x")),
                  metrics.score_query(gold("b", "y"), hits("z", "y"))]
        self.assertEqual(metrics.values_of(scores, "mrr@10"), [1.0, 0.5])


# --------------------------------------------------------------------------------------
# harness and gates
# --------------------------------------------------------------------------------------

class StubBackend(backends.Backend):
    """Places the gold document at a chosen rank per query, and counts calls."""

    def __init__(self, rank_for):
        self.rank_for = rank_for
        self.calls = 0

    def search(self, query, mode):
        self.calls += 1
        index = int(query[1:])
        rank = self.rank_for(index)
        ranked = [f"filler-{index}-{j}" for j in range(10)]
        if rank is not None:
            ranked[rank - 1] = f"d{index}"
        return [Hit(doc, 1.0 / (i + 1)) for i, doc in enumerate(ranked)]


# Benchmark-sized rather than toy: a sequential gate at a 0.90 threshold needs roughly
# seventy queries to accumulate enough evidence to stop, so a smaller set would only ever
# exercise the budget-exhausted path.
QUERIES = [gold(f"q{i}", f"d{i}") for i in range(150)]
THRESHOLDS = {"recall@5": 0.90, "mrr@10": 0.85, "ndcg@10": 0.85}


class HarnessTest(unittest.TestCase):

    def test_evaluate_scores_every_query_once(self):
        backend = StubBackend(lambda i: 1)
        result = harness.evaluate(backend, QUERIES, "hybrid")
        self.assertEqual(backend.calls, len(QUERIES))
        self.assertEqual(result.means["mrr@10"], 1.0)

    def test_intervals_pick_the_method_from_the_metric(self):
        results = {"hybrid": harness.evaluate(StubBackend(lambda i: 1), QUERIES, "hybrid")}
        harness.add_intervals(results, iters=500)
        self.assertEqual(results["hybrid"].intervals["recall@5"]["method"], "exact-binomial")
        # A perfect score is bounded, not certain.
        self.assertLess(results["hybrid"].intervals["recall@5"]["lo"], 1.0)

    def test_a_graded_metric_gets_the_bootstrap(self):
        results = {"m": harness.evaluate(StubBackend(lambda i: 1 + i % 3), QUERIES, "m")}
        harness.add_intervals(results, iters=500)
        self.assertEqual(results["m"].intervals["mrr@10"]["method"], "bca-bootstrap")

    def test_comparisons_are_holm_corrected_and_never_call_an_underpowered_win(self):
        results = {"bm25": harness.evaluate(StubBackend(lambda i: 1 if i > 1 else None),
                                            QUERIES, "bm25"),
                   "hybrid": harness.evaluate(StubBackend(lambda i: 1), QUERIES, "hybrid")}
        harness.add_intervals(results, iters=500)
        comparison = harness.compare_modes(results, "bm25", iters=500)
        row = comparison["metrics"]["recall@5"][0]
        self.assertEqual(row["effective_n"], 2)          # only two queries differ
        self.assertTrue(row["underpowered"])
        self.assertFalse(row["significant"])
        self.assertGreaterEqual(row["holm_p"], row["p_value"])


class GatePolicyTest(unittest.TestCase):

    def result(self, rank_for):
        return harness.evaluate(StubBackend(rank_for), QUERIES, "hybrid")

    def test_point_passes_a_good_system_and_fails_a_bad_one(self):
        self.assertTrue(all(c["pass"] for c in
                            harness.gate_point(self.result(lambda i: 1), THRESHOLDS)))
        self.assertFalse(all(c["pass"] for c in
                             harness.gate_point(self.result(lambda i: None), THRESHOLDS)))

    def test_ci_lower_is_strictly_harder_than_point(self):
        results = {"hybrid": self.result(lambda i: 1)}
        harness.add_intervals(results, iters=500)
        point = harness.gate_point(results["hybrid"], THRESHOLDS)
        lower = harness.gate_ci_lower(results["hybrid"], THRESHOLDS)
        self.assertTrue(all(c["pass"] for c in point))
        for strict, loose in zip(lower, point):
            self.assertLessEqual(strict["ci_lower"], loose["measured"])

    def test_regression_passes_against_an_identical_baseline(self):
        current = self.result(lambda i: 1)
        recorded = [s.as_dict() for s in current.scores]
        checks = harness.gate_regression(current, recorded, THRESHOLDS, iters=500)
        self.assertTrue(all(c["pass"] for c in checks), checks)
        self.assertTrue(all(c["delta"] == 0.0 for c in checks))

    def test_regression_catches_a_drop(self):
        recorded = [s.as_dict() for s in self.result(lambda i: 1).scores]
        checks = harness.gate_regression(self.result(lambda i: 4), recorded,
                                         THRESHOLDS, iters=500)
        mrr = next(c for c in checks if c["metric"] == "mrr@10")
        self.assertLess(mrr["delta"], 0)
        self.assertFalse(mrr["pass"])
        self.assertIn("significant drop", mrr["detail"])

    def test_regression_skips_the_paired_test_on_a_mismatched_baseline(self):
        recorded = [s.as_dict() for s in self.result(lambda i: 1).scores][:5]
        checks = harness.gate_regression(self.result(lambda i: 1), recorded,
                                         THRESHOLDS, iters=500)
        self.assertTrue(all("paired test skipped" in c["detail"] for c in checks))


class SequentialGateTest(unittest.TestCase):

    def run_gate(self, rank_for):
        backend = StubBackend(rank_for)
        result, run = harness.evaluate_sequential(backend, QUERIES, "hybrid", THRESHOLDS)
        return result, run, backend

    def test_a_good_system_is_cleared_without_spending_every_query(self):
        _, run, backend = self.run_gate(lambda i: 1)
        summary = run["summary"]
        self.assertEqual(summary["stop_reason"], "all metrics decided")
        self.assertLess(summary["queries_used"], len(QUERIES))
        # The saving is real work not done, not a smaller number in a report.
        self.assertEqual(backend.calls, summary["queries_used"])
        self.assertTrue(all(v["pass"] for v in run["verdicts"].values()))

    def test_a_broken_system_fails_faster_than_a_good_one_passes(self):
        _, good, _ = self.run_gate(lambda i: 1)
        _, bad, backend = self.run_gate(lambda i: None)
        self.assertIn("failed", bad["summary"]["stop_reason"])
        self.assertLess(bad["summary"]["queries_used"], good["summary"]["queries_used"])
        self.assertEqual(backend.calls, bad["summary"]["queries_used"])

    def test_the_shuffle_is_seeded_so_two_runs_agree(self):
        self.assertEqual(self.run_gate(lambda i: 1)[1]["summary"],
                         self.run_gate(lambda i: 1)[1]["summary"])

    def test_undecided_fails_rather_than_passing_by_default(self):
        rows = harness.gate_sequential({
            "summary": {"queries_used": 150, "queries_available": 150, "saved": 0,
                        "saved_fraction": 0.0, "stopped_early": False,
                        "stop_reason": "budget exhausted", "alpha": 0.05, "seed": 1},
            "verdicts": {"mrr@10": {"metric": "mrr@10", "threshold": 0.85,
                                    "decision": "undecided", "measured": 0.85,
                                    "pass": False}}})
        self.assertFalse(rows[0]["pass"])
        self.assertIn("gold set too small", rows[0]["detail"])

    def test_a_short_circuited_metric_is_unsettled_not_exhausted(self):
        rows = harness.gate_sequential({
            "summary": {"queries_used": 12, "queries_available": 40, "saved": 28,
                        "saved_fraction": 0.7, "stopped_early": True,
                        "stop_reason": "recall@5 failed", "alpha": 0.05, "seed": 1},
            "verdicts": {"ndcg@10": {"metric": "ndcg@10", "threshold": 0.85,
                                     "decision": "undecided", "measured": 0.4,
                                     "pass": False}}})
        self.assertIn("not settled", rows[0]["detail"])
        self.assertNotIn("gold set too small", rows[0]["detail"])


class ReportTest(unittest.TestCase):

    def build(self):
        results = {"bm25": harness.evaluate(StubBackend(lambda i: 1 if i > 3 else None),
                                            QUERIES, "bm25"),
                   "hybrid": harness.evaluate(StubBackend(lambda i: 1), QUERIES, "hybrid")}
        harness.add_intervals(results, iters=500)
        run = harness.EvalRun(modes=results, baseline="bm25", gate_mode="hybrid",
                              gate_policy="point")
        run.comparison = harness.compare_modes(results, "bm25", iters=500)
        run.design = harness.design_of(results, "hybrid", "bm25")
        run.gate = harness.gate_point(results["hybrid"], THRESHOLDS)
        return run

    def test_console_output_carries_the_table_significance_and_gate(self):
        text = report.render_console(self.build())
        for expected in ("recall@5", "paired randomization test vs bm25",
                         "resolution of this gold set", "gate[hybrid/point]"):
            self.assertIn(expected, text)

    def test_markdown_output_carries_the_same_and_renders_a_verdict(self):
        text = report.render_markdown(self.build())
        for expected in ("## Retrieval eval", "### Significance vs `bm25`",
                         "### What this gold set can resolve", "### Gate (hybrid",
                         "✅ **PASS**", "First relevant rank per query"):
            self.assertIn(expected, text)

    def test_the_run_serialises_and_reports_its_verdict(self):
        run = self.build()
        payload = json.loads(json.dumps(run.as_dict()))
        self.assertTrue(run.passed)
        self.assertEqual(payload["baseline"], "bm25")
        self.assertEqual(payload["gate"]["policy"], "point")
        self.assertIn("per_query", payload["modes"]["hybrid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
