import math
from typing import Iterable

import pytest

from src.Algorithm.Match import DatabaseBM25Index
from src.Indexor.Chunker.Tokenizer.TokenNormalizer import tokenize_text


class _PostingDatabase:
    """Provide deterministic postings and record database fetches."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.rows = [
            ("cache", "file", 0, 2, 2, 4),
            ("cache", "file", 1, 1, 2, 2),
            ("lookup", "file", 0, 1, 1, 4),
            ("table", "file", 1, 2, 1, 2),
            ("value", "file", 2, 3, 1, 3),
        ]

    def get_bm25_postings(
            self, tokens: Iterable[str]
            ) -> tuple[list[tuple[str, str, int, int, int, int]], int, int]:
        """Return matching rows and record one postings query."""
        token_list = list(tokens)
        self.calls.append(token_list)
        selected = set(token_list)
        return [row for row in self.rows if row[0] in selected], 3, 9


def _reference_search(
        database: _PostingDatabase,
        query: str,
        k1: float,
        b: float,
        boost: float,
        top_k: int,
        ) -> list[tuple[tuple[str, int], float]]:
    """Calculate BM25 scores with the original scalar formula."""
    tokens = list(dict.fromkeys(tokenize_text(query)))
    rows, chunk_count, total_token_lengths = database.get_bm25_postings(
        tokens
    )
    if not rows or chunk_count == 0:
        return []
    average_length = total_token_lengths / chunk_count
    scores: dict[tuple[str, int], float] = {}
    for (
            token, file_hash, chunk_id, frequency,
            document_frequency, length) in rows:
        idf = math.log(
            1.0 + (chunk_count - document_frequency + 0.5) /
            (document_frequency + 0.5)
        )
        denominator = frequency + k1 * (
            1.0 - b + b * (length / average_length)
        )
        key = (file_hash, chunk_id)
        scores[key] = scores.get(key, 0.0) + (
            idf * frequency * (k1 + 1.0) / denominator * boost
        )
    return sorted(
        scores.items(), key=lambda item: item[1], reverse=True
    )[:top_k]


def test_batch_search_matches_scalar_bm25_scores() -> None:
    """Batch results should preserve the existing BM25 score calculation."""
    k1 = 0.35
    b = 0.25
    boost = 3.5
    queries = [["cache lookup"], ["cache table"], ["missing"]]
    batch_database = _PostingDatabase()
    index = DatabaseBM25Index(batch_database, k1, b, boost)

    results = index.search_many(queries, top_k=3)

    for query, actual in zip(queries, results, strict=True):
        reference_database = _PostingDatabase()
        expected = _reference_search(
            reference_database, query[0], k1, b, boost, 3
        )
        assert [key for key, _ in actual] == [
            key for key, _ in expected
        ]
        assert [score for _, score in actual] == pytest.approx(
            [score for _, score in expected]
        )


def test_batch_fetches_shared_postings_once_and_reuses_them() -> None:
    """Shared and missing-token postings should stay cached in-process."""
    database = _PostingDatabase()
    index = DatabaseBM25Index(database)

    index.search_many(
        [["cache lookup"], ["cache table"], ["missing"]], top_k=2
    )
    index.search_many([["cache"], ["missing"]], top_k=2)

    assert database.calls == [["cache", "lookup", "missing", "table"]]


def test_search_uses_cached_postings_after_the_first_call() -> None:
    """Single-query calls should reuse postings loaded by an earlier call."""
    database = _PostingDatabase()
    index = DatabaseBM25Index(database)

    first = index.search(["cache", "lookup"], top_k=2)
    second = index.search(["cache", "lookup"], top_k=2)

    assert first == second
    assert len(database.calls) == 1
