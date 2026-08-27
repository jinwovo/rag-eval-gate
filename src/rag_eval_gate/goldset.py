"""Loading a gold set — JSONL, or the TREC qrels everyone already has.

Two formats, because there are two kinds of user. Someone starting from scratch writes
JSONL by hand:

    {"query": "how do I rotate a key", "relevant_doc_ids": ["kms-rotate"]}
    {"id": "q7", "query": "...", "relevant_doc_ids": ["a", "b"], "lang": "ko"}

Someone with an existing IR setup already has qrels and should not have to convert them:

    query-id  corpus-id  score
    1         31715818   1

qrels carry query *ids*, not text, so they need a queries file alongside — unless the
rankings come from a TREC run file, which is addressed by id too and needs no text at all.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["GoldQuery", "load_gold", "load_jsonl_gold", "load_trec_qrels", "GoldSetError"]


class GoldSetError(ValueError):
    """The gold set could not be read, or read but could not be used."""


@dataclass(frozen=True)
class GoldQuery:
    """One judged query. `key` is what gets sent to the backend."""

    query_id: str
    text: str
    relevant: frozenset[str]
    attributes: dict = field(default_factory=dict, compare=False)

    @property
    def key(self) -> str:
        """A run file is addressed by id; everything else searches by text."""
        return self.text or self.query_id


def load_jsonl_gold(path: str | Path) -> list[GoldQuery]:
    queries: list[GoldQuery] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise GoldSetError(f"{path}:{number}: {e}") from e
        relevant = row.get("relevant_doc_ids") or row.get("relevant") or []
        if isinstance(relevant, str):
            relevant = [relevant]
        text = str(row.get("query", "")).strip()
        query_id = str(row.get("id") or row.get("query_id") or text or number)
        if not text and not row.get("id"):
            raise GoldSetError(f"{path}:{number}: needs a 'query' or an 'id'")
        if not relevant:
            raise GoldSetError(f"{path}:{number}: no relevant_doc_ids — a query with no "
                               "judgements scores zero for reasons unrelated to retrieval; "
                               "remove it rather than shipping it")
        queries.append(GoldQuery(query_id, text, frozenset(str(d) for d in relevant),
                                 {k: v for k, v in row.items()
                                  if k not in {"query", "relevant_doc_ids", "relevant", "id"}}))
    if not queries:
        raise GoldSetError(f"{path}: no queries")
    return queries


def load_trec_qrels(path: str | Path, queries_file: str | Path | None = None,
                    min_relevance: int = 1) -> list[GoldQuery]:
    """TREC qrels, optionally joined to a queries file for the text.

    Graded judgements are binarised at `min_relevance`. That is fine for recall and MRR and
    it changes what nDCG means, so anything comparing against published graded-gain numbers
    should say so.
    """
    relevant: dict[str, set[str]] = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts or parts[0] in {"query-id", "query_id", "qid"}:
            continue                                        # header, in either spelling
        if len(parts) < 3:
            raise GoldSetError(f"{path}:{number}: expected at least 3 columns")
        # Classic TREC is `qid iter docid rel`; the HuggingFace flavour drops `iter`.
        query_id, doc_id, score = (parts[0], parts[2], parts[3]) if len(parts) >= 4 \
            else (parts[0], parts[1], parts[2])
        try:
            if int(float(score)) < min_relevance:
                continue
        except ValueError:
            raise GoldSetError(f"{path}:{number}: '{score}' is not a relevance score") from None
        relevant.setdefault(query_id, set()).add(doc_id)

    texts: dict[str, str] = {}
    if queries_file:
        for line in Path(queries_file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts[str(row.get("_id") or row.get("id") or row.get("query_id"))] = \
                str(row.get("text") or row.get("query") or "")

    queries = [GoldQuery(qid, texts.get(qid, ""), frozenset(docs))
               for qid, docs in sorted(relevant.items())]
    if not queries:
        raise GoldSetError(f"{path}: no judgements at or above relevance {min_relevance}")
    return queries


def load_gold(path: str | Path, queries_file: str | Path | None = None,
              min_relevance: int = 1) -> list[GoldQuery]:
    """Pick the loader from the file, so `--gold` takes either format."""
    suffix = Path(path).suffix.lower()
    if suffix in {".tsv", ".txt", ".qrels"}:
        return load_trec_qrels(path, queries_file, min_relevance)
    return load_jsonl_gold(path)


def shape(queries: list[GoldQuery]) -> dict:
    """Facts about the labels that decide how the metrics have to be treated."""
    counts = [len(q.relevant) for q in queries]
    with_text = sum(1 for q in queries if q.text)
    return {
        "n": len(queries),
        "min_relevant": min(counts),
        "max_relevant": max(counts),
        "mean_relevant": sum(counts) / len(counts),
        # One relevant document per query makes Recall@k a 0/1 outcome, so it is a binomial
        # proportion and gets the exact interval rather than a bootstrap.
        "recall_is_binomial": max(counts) == 1,
        "queries_with_text": with_text,
    }
