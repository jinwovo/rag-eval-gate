"""Retrieval evaluation that reports what it can and cannot resolve.

A score is an estimate from a finite query sample, so nothing here reports a bare number.
Metrics arrive with intervals, comparisons with p-values corrected for having asked several
questions at once, and every gold set with a statement of the differences it is too small
to detect.

    from rag_eval_gate import HttpBackend, load_gold, evaluate, add_intervals

    queries = load_gold("gold.jsonl")
    backend = HttpBackend("http://localhost:8080/api/search?q={query}&mode={mode}")
    result = evaluate(backend, queries, "hybrid")
    add_intervals({"hybrid": result}, iters=10_000)
    print(result.means["mrr@10"], result.intervals["mrr@10"])

The statistical layer is usable on its own — `stats` for intervals and paired tests,
`sequential` for anytime-valid gates, `conformal` for distribution-free guarantees, and
`ppi` for a valid interval on a quantity only a biased LLM judge has scored at scale, and
`adaptive` for a guarantee that survives the corpus moving underneath it.
"""
from .adaptive import AdaptiveConformal, DtACI, coverage_bound
from .audit import (ComparisonAudit, MetricAudit, audit_comparison, audit_metric,
                    differing_query_bounds)
from .backends import (Backend, BackendError, CommandBackend, Hit, HttpBackend,
                       RunFileBackend, build_backend)
from .goldset import GoldQuery, GoldSetError, load_gold, shape
from .harness import (EvalRun, ModeResult, add_intervals, compare_modes, design_of,
                      evaluate, evaluate_sequential)
from .metrics import METRICS, QueryScore, aggregate, score_query, values_of
from .ppi import PPIEstimate, classical_interval, ppi_mean
from .version import __version__

__all__ = [
    "MetricAudit", "ComparisonAudit", "audit_metric", "audit_comparison",
    "differing_query_bounds",
    "Backend", "BackendError", "CommandBackend", "Hit", "HttpBackend", "RunFileBackend",
    "build_backend", "GoldQuery", "GoldSetError", "load_gold", "shape",
    "EvalRun", "ModeResult", "add_intervals", "compare_modes", "design_of", "evaluate",
    "evaluate_sequential", "METRICS", "QueryScore", "aggregate", "score_query",
    "values_of", "PPIEstimate", "ppi_mean", "classical_interval",
    "AdaptiveConformal", "DtACI", "coverage_bound", "__version__",
]
