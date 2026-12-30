"""Frozen Okapi BM25. Pool-local collection. Standard library only."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from . import BM25_B, BM25_K1
from .context_ranking import rank_by_scores
from .models import RecordEnvelope, reject_evaluation_kwargs

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase ASCII alphanumeric runs. No stemming or stopwords."""
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(
        self,
        documents: Sequence[tuple[str, str]],
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids = [doc_id for doc_id, _ in documents]
        self.tokenized = [tokenize(text) for _, text in documents]
        self.doc_len = [len(tokens) for tokens in self.tokenized]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        df: Counter[str] = Counter()
        for tokens in self.tokenized:
            df.update(set(tokens))
        n = len(self.tokenized)
        self.idf = {term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()}
        self.tf = [Counter(tokens) for tokens in self.tokenized]

    def score_map(self, query: str) -> dict[str, float]:
        q_tokens = tokenize(query)
        return {doc_id: self._score_doc(q_tokens, i) for i, doc_id in enumerate(self.doc_ids)}

    def _score_doc(self, q_tokens: Iterable[str], doc_index: int) -> float:
        tf = self.tf[doc_index]
        dl = self.doc_len[doc_index]
        denom_scale = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl)) if self.avgdl else self.k1
        total = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            idf = self.idf.get(term, 0.0)
            total += idf * (freq * (self.k1 + 1.0)) / (freq + denom_scale)
        return total


def bm25_scores(query: RecordEnvelope, pool: Sequence[RecordEnvelope], **kwargs: object) -> dict[str, float]:
    reject_evaluation_kwargs(kwargs)
    if not pool:
        return {}
    index = BM25Index([(record.record_id, record.text) for record in pool])
    return index.score_map(query.text)


def rank_bm25(
    query: RecordEnvelope,
    pool: Sequence[RecordEnvelope],
    *,
    use_graph_ties: bool = False,
    scores: Mapping[str, float] | None = None,
    **kwargs: object,
) -> list[str]:
    reject_evaluation_kwargs(kwargs)
    if not pool:
        return []
    score_values = dict(scores) if scores is not None else bm25_scores(query, pool)
    return rank_by_scores(query, pool, score_values, use_graph_ties=use_graph_ties)
