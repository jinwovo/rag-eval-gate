"""Audit a published number without the data behind it.

Every retrieval paper, blog post and README has a table like

    | mode   | Recall@5 | MRR@10 |
    | bm25   | 0.70     | 0.67   |
    | hybrid | 1.00     | 0.95   |

and almost none of them say how many queries it took or what the numbers can support. That
is usually answerable anyway: a mean over `n` items, on a metric bounded in [0, 1], already
pins down more than most authors realise.

Three questions get answered from the table alone:

1. **How wide is that number really?** With one relevant document per query, Recall@k is a
   count of successes and the exact binomial interval applies — no other information needed.
   For a graded metric the variance is unknown but bounded: a [0, 1] variable with mean `m`
   has variance at most `m(1-m)`, so there is a widest-possible interval and it is worth
   knowing before quoting three decimal places.

2. **Could the reported lift have been significant?** A paired randomization test on `k`
   differing queries cannot return a two-sided p below `2/2^k`, and the two reported means
   bound `k` without needing the per-query data. When even the most favourable overlap
   leaves that floor above 0.05, the comparison could not have reached significance — which
   is a fact about the table, not a criticism of the system.

3. **What would it take?** The queries needed to resolve an improvement of a given size.

Nothing here is a substitute for the per-query data; it is what can be said when the
per-query data is not on offer, which is the usual case when reading someone else's results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import stats

__all__ = ["MetricAudit", "ComparisonAudit", "audit_metric", "audit_comparison",
           "differing_query_bounds", "render"]

ALPHA = 0.05
POWER = 0.80
# A reported mean that is not a clean multiple of 1/n cannot be a count of successes.
BINARY_TOLERANCE = 1e-6


@dataclass
class MetricAudit:
    metric: str
    value: float
    n: int
    binary: bool
    lo: float
    hi: float
    method: str
    successes: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def as_dict(self) -> dict:
        return {"metric": self.metric, "value": self.value, "n": self.n,
                "binary": self.binary, "lo": self.lo, "hi": self.hi,
                "width": self.width, "method": self.method,
                "successes": self.successes, "notes": self.notes}


@dataclass
class ComparisonAudit:
    metric: str
    value: float
    baseline: float
    n: int
    binary: bool
    delta: float
    k_min: int
    k_max: int
    floor_p_best: float          # the smallest p attainable, under the kindest overlap
    floor_p_worst: float         # ... and under the least kind
    resolvable: bool             # can *any* overlap reach p < 0.05?
    determined: bool             # do the two means pin k down exactly?
    queries_for_delta: int | None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"metric": self.metric, "value": self.value, "baseline": self.baseline,
                "n": self.n, "binary": self.binary, "delta": self.delta,
                "k_min": self.k_min, "k_max": self.k_max,
                "floor_p_best": self.floor_p_best, "floor_p_worst": self.floor_p_worst,
                "resolvable": self.resolvable, "determined": self.determined,
                "queries_for_delta": self.queries_for_delta, "notes": self.notes}


def _looks_binary(value: float, n: int) -> bool:
    """True when the mean is a clean count of successes over n."""
    return abs(value * n - round(value * n)) < BINARY_TOLERANCE * max(1, n)


def audit_metric(metric: str, value: float, n: int, binary: bool | None = None) -> MetricAudit:
    """The interval a single reported mean actually supports.

    `binary=None` infers it: Recall@k with one relevant document per query is a per-query
    0/1 outcome, and its mean is then a multiple of 1/n. The inference is reported rather
    than assumed silently, because it changes which interval applies.
    """
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{metric} must lie in [0, 1], got {value}")
    if n < 2:
        raise ValueError(f"need at least 2 queries, got {n}")

    notes: list[str] = []
    if binary is None:
        binary = metric.lower().startswith("recall") and _looks_binary(value, n)
        if binary:
            notes.append("treated as a per-query 0/1 outcome (Recall@k with one relevant "
                         "document per query); pass --graded if that is wrong")

    if binary:
        if not _looks_binary(value, n):
            raise ValueError(f"{value} is not a multiple of 1/{n}, so it cannot be a "
                             f"success count over {n} queries")
        successes = round(value * n)
        lo, hi = stats.clopper_pearson(successes, n, ALPHA)
        return MetricAudit(metric, value, n, True, lo, hi, "exact binomial",
                           successes, notes)

    # Graded metric: the per-query spread is unknown, but a [0, 1] variable with mean m has
    # variance at most m(1-m) (attained by a Bernoulli). That is the widest the interval can
    # be — the conservative thing to quote when the per-query scores are not on offer.
    half = stats.NormalDist().inv_cdf(1 - ALPHA / 2) * math.sqrt(value * (1 - value) / n)
    notes.append("per-query scores unknown; this is the widest the interval can be, "
                 "attained when every query scores 0 or 1")
    return MetricAudit(metric, value, n, False, max(0.0, value - half),
                       min(1.0, value + half), "maximum-variance bound", None, notes)


def differing_query_bounds(value: float, baseline: float, n: int,
                           binary: bool) -> tuple[int, int, bool]:
    """How many queries must differ between two systems, given only their means.

    Returns (minimum, maximum, exactly determined).

    For a 0/1 metric with `a` and `b` successes out of `n`, write `d1` for the queries the
    first system wins and `d2` for those it loses. Then `d1 - d2 = a - b` and the count that
    differs is `d1 + d2`, with `d1` ranging over `[max(0, a-b), min(a, n-b)]`. When that
    range collapses to a point — which is what happens against a perfect score — the two
    published means determine the number exactly.

    For a graded metric each differing query can move the mean by at most `1/n`, so at least
    `ceil(|delta| * n)` of them differ; the upper bound is `n`.
    """
    delta = value - baseline
    if binary:
        a, b = round(value * n), round(baseline * n)
        low_d1, high_d1 = max(0, a - b), min(a, n - b)
        k_min = 2 * low_d1 - (a - b)
        k_max = 2 * high_d1 - (a - b)
        return k_min, k_max, k_min == k_max
    return math.ceil(abs(delta) * n), n, False


def audit_comparison(metric: str, value: float, baseline: float, n: int,
                     binary: bool | None = None) -> ComparisonAudit:
    """What a reported lift between two means can and cannot establish."""
    if binary is None:
        binary = (metric.lower().startswith("recall")
                  and _looks_binary(value, n) and _looks_binary(baseline, n))
    for name, v in (("value", value), ("baseline", baseline)):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1], got {v}")
    if n < 2:
        raise ValueError(f"need at least 2 queries, got {n}")

    k_min, k_max, determined = differing_query_bounds(value, baseline, n, binary)
    # More differing queries means a smaller attainable p, so k_max gives the best case.
    floor_best = stats.min_attainable_p(k_max)
    floor_worst = stats.min_attainable_p(k_min)

    notes: list[str] = []
    if determined:
        notes.append(f"the two means determine it exactly: {k_min} of {n} queries differ")
    elif binary:
        notes.append(f"between {k_min} and {k_max} of {n} queries differ, depending on "
                     f"which ones each system got right")
    else:
        notes.append(f"at least {k_min} of {n} queries differ (each one can move the mean "
                     f"by at most 1/{n}); the per-query data would pin it down")

    # Sample size to resolve this difference again. A paired test cares about the spread
    # of the per-query *differences*, not of the raw scores. For a 0/1 metric that spread is
    # exact given k: each difference is -1, 0 or +1, so Var(d) = k/n - delta^2. Taking the
    # largest admissible k gives the conservative answer. For a graded metric the
    # differences are unknown and the [0, 1] variance bound is the best available.
    delta = value - baseline
    if binary:
        spread = math.sqrt(max(0.0, k_max / n - delta ** 2))
    else:
        spread = math.sqrt(max(value * (1 - value), baseline * (1 - baseline)))
    needed = stats.required_queries(abs(delta), spread, ALPHA, POWER)

    return ComparisonAudit(metric, value, baseline, n, binary, value - baseline,
                           k_min, k_max, floor_best, floor_worst,
                           resolvable=floor_best < ALPHA, determined=determined,
                           queries_for_delta=needed, notes=notes)


def render(metric_audit: MetricAudit, comparison: ComparisonAudit | None) -> str:
    out: list[str] = []
    add = out.append
    m = metric_audit

    add(f"{m.metric} = {m.value:.3f} on {m.n} queries")
    if m.successes is not None:
        add(f"  that is {m.successes}/{m.n} successes")
    for note in m.notes:
        add(f"  note: {note}")
    add("")
    add(f"  95% interval   [{m.lo:.3f}, {m.hi:.3f}]   width {m.width:.3f}   ({m.method})")
    if m.width > 0.15:
        add(f"  The reported figure is {m.width * 100:.0f} points wide. Quoting it to two "
            f"decimal places implies a precision {m.n} queries cannot deliver.")
    add("")

    if comparison is None:
        return "\n".join(out) + "\n"

    c = comparison
    add(f"Claimed lift {c.delta:+.3f} over {c.baseline:.3f}")
    for note in c.notes:
        add(f"  note: {note}")
    add("")
    if c.determined:
        add(f"  smallest attainable p   {c.floor_p_worst:.4f}")
    else:
        add(f"  smallest attainable p   {c.floor_p_best:.4f} (best case) to "
            f"{c.floor_p_worst:.4f} (worst)")
    add("")
    if not c.resolvable:
        add("  UNRESOLVABLE. Under every possible overlap of the two systems' successes,")
        add("  a paired test on this many differing queries has a floor above 0.05, so no")
        add("  outcome of that comparison could have reached significance. This is a fact")
        add("  about the sample size, not about the systems.")
    elif c.floor_p_worst >= ALPHA:
        add("  POSSIBLY UNRESOLVABLE. It depends on which queries each system got right —")
        add("  information the published table does not contain. Ask for the per-query")
        add("  scores, or for the paired test.")
    else:
        add("  Resolvable in principle. Whether it *was* resolved needs the paired test;")
        add("  a difference in means is not evidence on its own.")
    add("")
    if c.queries_for_delta:
        add(f"  To resolve {abs(c.delta):+.3f} again at 80% power, assuming the widest")
        add(f"  per-query spread consistent with these means: {c.queries_for_delta:,} queries.")
    return "\n".join(out) + "\n"
