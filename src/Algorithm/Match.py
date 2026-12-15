from typing import TYPE_CHECKING, List, Tuple
from dataclasses import dataclass
import heapq
import math
import time

import numpy as np
from numpy.typing import NDArray

from Indexor.Chunker.Tokenizer.TokenNormalizer import tokenize_text

if TYPE_CHECKING:
    from DataHandler.DatabaseHandler.DataBaseHandler import DataBaseHandler

ChunkKey = int | tuple[str, int]
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for",
    "from", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "with",
}


@dataclass(frozen=True)
class _TokenPostings:
    """Compact posting arrays cached for one normalized token."""

    chunk_indexes: NDArray[np.int64]
    frequencies: NDArray[np.int64]
    chunk_lengths: NDArray[np.int64]
    document_frequency: int


class DatabaseBM25Index:
    """BM25 matcher that reads only query postings from SQLite."""

    __STOPWORDS = STOPWORDS

    def __init__(
            self,
            database: "DataBaseHandler",
            k1: float = 0.35,
            b: float = 0.25,
            exact_match_boost: float = 3.5) -> None:
        """Initialize a database-backed BM25 matcher."""
        self.__database = database
        self.k1 = k1
        self.b = b
        self.exact_match_boost = exact_match_boost
        self.__postings: dict[str, _TokenPostings] = {}
        self.__chunk_indexes: dict[ChunkKey, int] = {}
        self.__chunk_keys: list[ChunkKey] = []
        self.__chunk_count = 0
        self.__total_token_lengths = 0
        self.__has_corpus_stats = False

    def search(
            self,
            query_tokens: List[str],
            top_k: int = 10) -> List[Tuple[ChunkKey, float]]:
        """Return ranked chunks for one query.

        Args:
            query_tokens: Query text or tokens to normalize and search.
            top_k: Maximum number of chunks to return.

        Returns:
            Ranked chunk keys and BM25 scores.
        """
        return self.search_many([query_tokens], top_k)[0]

    def search_many(
            self,
            queries: List[List[str]],
            top_k: int = 10,
            ) -> List[List[Tuple[ChunkKey, float]]]:
        """Score multiple queries while fetching shared postings once.

        Args:
            queries: Query strings grouped as token lists.
            top_k: Maximum number of chunks returned for each query.

        Returns:
            Ranked chunk keys and scores for each query, in input order.
        """
        start = time.perf_counter()
        print(f"start search: {time.perf_counter() - start}")
        if top_k <= 0:
            return [[] for _ in queries]

        tokens_by_query = [
            list(dict.fromkeys(tokenize_text(" ".join(query))))
            for query in queries
        ]
        missing_tokens = sorted({
            token
            for query_tokens in tokens_by_query
            for token in query_tokens
            if token not in self.__postings
        })
        if missing_tokens:
            self.__load_postings(missing_tokens)
        print(f"end database: {time.perf_counter() - start}")

        results = [
            self.__score_query(tokens, top_k)
            for tokens in tokens_by_query
        ]
        print(f"end calculation: {time.perf_counter() - start}")
        return results

    def __load_postings(self, tokens: List[str]) -> None:
        """Fetch missing token postings in bounded database batches."""
        # Stay below SQLite's usual bound-variable limit.
        batch_size = 500
        for offset in range(0, len(tokens), batch_size):
            batch = tokens[offset:offset + batch_size]
            rows, chunk_count, total_token_lengths = (
                self.__database.get_bm25_postings(batch)
            )
            if not self.__has_corpus_stats:
                self.__chunk_count = chunk_count
                self.__total_token_lengths = total_token_lengths
                self.__has_corpus_stats = True
            self.__cache_postings(batch, rows)

    def __cache_postings(
            self,
            tokens: List[str],
            rows: List[Tuple[str, str, int, int, int, int]],
            ) -> None:
        """Store complete posting lists as compact NumPy arrays."""
        rows_by_token: dict[str, list[tuple[str, str, int, int, int, int]]] = {
            token: [] for token in tokens
        }
        for row in rows:
            rows_by_token[row[0]].append(row)

        for token in tokens:
            token_rows = rows_by_token[token]
            chunk_indexes: list[int] = []
            frequencies: list[int] = []
            chunk_lengths: list[int] = []
            for row in token_rows:
                chunk_key = (row[1], row[2])
                chunk_index = self.__chunk_indexes.get(chunk_key)
                if chunk_index is None:
                    chunk_index = len(self.__chunk_keys)
                    self.__chunk_indexes[chunk_key] = chunk_index
                    self.__chunk_keys.append(chunk_key)
                chunk_indexes.append(chunk_index)
                frequencies.append(row[3])
                chunk_lengths.append(row[5])
            self.__postings[token] = _TokenPostings(
                chunk_indexes=np.asarray(chunk_indexes, dtype=np.int64),
                frequencies=np.asarray(frequencies, dtype=np.int64),
                chunk_lengths=np.asarray(chunk_lengths, dtype=np.int64),
                document_frequency=(token_rows[0][4] if token_rows else 0),
            )

    def __score_query(
            self, tokens: List[str], top_k: int
            ) -> List[Tuple[ChunkKey, float]]:
        """Score one normalized query from cached postings."""
        if not tokens or self.__chunk_count == 0:
            return []
        average_length = (
            self.__total_token_lengths / self.__chunk_count
        )
        if average_length == 0.0:
            return []

        chunk_indexes: list[NDArray[np.int64]] = []
        contributions: list[NDArray[np.float64]] = []
        for token in tokens:
            postings = self.__postings[token]
            if postings.document_frequency == 0:
                continue
            chunk_indexes.append(postings.chunk_indexes)
            contributions.append(self.__term_contributions(
                token, postings, average_length
            ))
        if not chunk_indexes:
            return []

        all_indexes = np.concatenate(chunk_indexes)
        all_contributions = np.concatenate(contributions)
        candidate_indexes, inverse = np.unique(
            all_indexes, return_inverse=True
        )
        scores = np.bincount(
            inverse, weights=all_contributions,
            minlength=len(candidate_indexes),
        )
        candidates = [
            (self.__chunk_keys[int(index)], float(score))
            for index, score in zip(candidate_indexes, scores)
        ]
        return heapq.nlargest(
            top_k, candidates, key=lambda item: item[1]
        )

    def __term_contributions(
            self,
            token: str,
            postings: _TokenPostings,
            average_length: float,
            ) -> NDArray[np.float64]:
        """Calculate one token's BM25 contribution for all its chunks."""
        idf = math.log(
            1.0 + (self.__chunk_count - postings.document_frequency + 0.5) /
            (postings.document_frequency + 0.5)
        )
        denominator = postings.frequencies + self.k1 * (
            1.0 - self.b + self.b * (
                postings.chunk_lengths / average_length
            )
        )
        boost = 1.0 if token in self.__STOPWORDS else self.exact_match_boost
        return idf * (
            postings.frequencies * (self.k1 + 1.0) / denominator
        ) * boost
