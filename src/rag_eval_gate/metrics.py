"""Ranking metrics, scored per query so everything downstream has something to work with.

Aggregates are the last step, not the first. An interval, a paired test and a sequential
gate all need the per-query values, and a harness that averages early throws away the only
thing that makes a score defensible.

Two details that are easy to get wrong and quietly inflate results:

* **Deduplicate to the unit being judged.** Retrieval usually returns chunks while gold sets
  judge documents, so one document's several matching chunks would otherwise occupy several
  ranks — and DCG can then exceed the ideal DCG, putting nDCG above 1.
* **Cap the ideal at the cutoff.** With more relevant documents than the ranking depth, the
  ideal DCG has to be truncated at `k` too, or every query is scored against a ceiling it
  could not have reached.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .backends import Hit
from .goldset import GoldQuery

__all__ = ["QueryScore", "METRICS", "score_query", "aggregate", "values_of"]

# Reported metrics, and the per-query attribute each averages.
METRICS: dict[str, str] = {
    "recall@5": "recall_at_5",
    "recall@10": "recall_at_10",
    "mrr@10": "reciprocal_rank",
    "ndcg@10": "ndcg",
}
DEPTH = 10
RECALL_CUTOFFS = (5, 10)


@dataclass
class QueryScore:
    """Everything one query produced, keeping the ranking for the report."""

    query_id: str
    query: str
    relevant: list[str]
    ranked: list[str]
    first_hit_rank: int | None
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank: float
    ndcg: float

    def as_dict(self) -> dict:
        return {
            "query_id": self.query_id, "query": self.query, "relevant": self.relevant,
            "ranked": self.ranked, "first_hit_rank": self.first_hit_rank,
            "recall@5": self.recall_at_5, "recall@10": self.recall_at_10,
            "rr": self.reciprocal_rank, "ndcg": self.ndcg,
        }


def dedupe(hits: list[Hit], depth: int = DEPTH) -> list[str]:
    """Document ids in rank order, first occurrence wins, truncated to `depth`."""
    seen: dict[str, None] = {}
    for hit in hits:
        seen.setdefault(hit.doc_id, None)
        if len(seen) >= depth:
            break
    return list(seen)


def score_query(gold: GoldQuery, hits: list[Hit], depth: int = DEPTH) -> QueryScore:
    ranked = dedupe(hits, depth)
    relevant = gold.relevant

    recalls = {}
    for k in RECALL_CUTOFFS:
        found = sum(1 for doc in ranked[:k] if doc in relevant)
        recalls[k] = found / len(relevant) if relevant else 0.0

    first = next((i + 1 for i, doc in enumerate(ranked) if doc in relevant), None)

    dcg = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ranked) if doc in relevant)
    # The ideal is capped at the ranking depth: a query with 20 relevant documents cannot
    # place them all in a top-10, and scoring it against 20 makes nDCG unreachable.
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), depth)))

    return QueryScore(
        query_id=gold.query_id,
        query=gold.text or gold.query_id,
        relevant=sorted(relevant),
        ranked=ranked,
        first_hit_rank=first,
        recall_at_5=recalls[5],
        recall_at_10=recalls[10],
        reciprocal_rank=1.0 / first if first else 0.0,
        ndcg=dcg / ideal if ideal else 0.0,
    )


def values_of(scores: list[QueryScore], metric: str) -> list[float]:
    return [float(getattr(s, METRICS[metric])) for s in scores]


def aggregate(scores: list[QueryScore]) -> dict[str, float]:
    if not scores:
        return {metric: 0.0 for metric in METRICS}
    return {metric: sum(values_of(scores, metric)) / len(scores) for metric in METRICS}
