from Indexor.Indexor import Indexor
from Indexor.Chunker.RangeSplitter import DEFAULT_OVERLAP_RATIO
from Algorithm import DatabaseBM25Index
from Algorithm.Match import ChunkKey
from DataHandler.DatabaseHandler.DataBaseHandler import DataBaseHandler
from DataHandler import CacheHandler
from pathlib import Path
from typing import List, Sequence, cast
from Model import (
    MinimalSource, MinimalSearchResults, MinimalAnswer, UnansweredQuestion,
)
from Helper import (
    create_answer_json_file,
    load_json_file,
)
from SLM import SLM
from SLM.embedding import MODEL_NAME2, Embedder
from llm_sdk import Small_LLM_Model
import time


TOP_K: int = 10
RETRIEVAL_CACHE_VERSION = (
    f"vector-segments-v1:relative-path-v1:{MODEL_NAME2}"
)


class RagError(Exception):
    def __init__(self, err: str) -> None:
        super().__init__(err)


class RAG:
    """
        RAG Class Definition:

        Core part of the RAG project. This class contain the method
            to run every part of the pipeline and handle the given database.
    """

    def __init__(
            self,
            database: Path,
            corpus: Path = Path("data/raw/vllm-0.10.1"),
            cache_directory: Path = Path("data/cache"),
            embedder: Embedder | None = None,
            embedding: bool = False,
            ) -> None:
        """Initialize RAG dependencies.

        Args:
            database: SQLite database path used by the RAG.
            corpus: Default directory to index.
            cache_directory: Directory used for query and answer caches.
            embedder: Optional preloaded embedder, created lazily if omitted.
            embedding: Enable embedding indexing and vector search.
        """
        self.start = time.perf_counter()
        self.__corpus = corpus.resolve()
        if not self.__corpus.is_dir():
            raise NotADirectoryError(self.__corpus)
        self.__database = DataBaseHandler(database)
        self.__bm25 = DatabaseBM25Index(self.__database)
        self.__cache = CacheHandler(cache_directory)
        self.__model = None
        self.__embedding_enabled = embedding
        self.__embedder = embedder if embedding else None

    def index(
            self,
            corpus: Path | None = None,
            max_chunk_size: int = 2000,
            overlap_ratio: float = DEFAULT_OVERLAP_RATIO) -> None:
        """
            Indexing method for the RAG. This method will launch
                the indexor pipeline on a given corpus path and
                will store the result into the RAG database. Embeddings
                are generated only when this instance enables them.

            Parameters:
                corpus: Path | The path to the corpus that will be indexed
                max_chunk_size: int | The maximum size* of text a Chunk
                    refers to
                overlap_ratio: Fraction shared between Markdown and text
                    chunks.

            *If not precise the max chunk size will be set to 2000 char
        """
        selected_corpus = self.__corpus if corpus is None else corpus.resolve()
        print("Start indexing")
        indexor: Indexor = Indexor(
            self.__database,
            self.__get_embedder() if self.__embedding_enabled else None,
            max_chunk_size,
            overlap_ratio,
        )
        indexor.generate_chunks(selected_corpus, include_existing=False)
        self.__database.refresh_bm25_metadata()
        self.__bm25 = DatabaseBM25Index(self.__database)
        print("End of Indexing...")

    def search(
            self,
            query: str,
            k: int) -> list[MinimalSource]:
        """Return matching source locations using the configured mode.

        Args:
            query: User request to search for.
            k: Maximum number of source chunks to return.

        Raises:
            RagError: If embedding retrieval is enabled but vectors are
                missing or incomplete.
        """
        if k <= 0:
            return []
        if self.__embedding_enabled:
            total_chunks, embedded_chunks = (
                self.__database.get_chunk_vector_coverage()
            )
            if total_chunks == 0:
                return []
            if embedded_chunks == 0:
                raise RagError(
                    "Only BM25 chunks, need reindexing for hybrid retrieval"
                )
            if embedded_chunks != total_chunks:
                raise RagError(
                    "Each chunk must have their corresponding vectors"
                )
        cache_version = self.__get_cache_version()
        print(f"database version: {time.perf_counter() - self.start}")
        cached = self.__cache.get_search_result(query, k, cache_version)
        print(f"cache query: {time.perf_counter() - self.start}")
        if cached is not None:
            return cached
        if self.__embedding_enabled:
            query_embedding = self.__get_embedder().embed_query(query)
            matches = self.__database.search_vectors(
                cast(Sequence[float], query_embedding), k
            )
        else:
            matches = self.__bm25.search([query], k)
        sources = self.__sources_from_matches(matches)
        self.__cache.store_search_result(
            query, k, cache_version, sources
        )
        return sources

    def __sources_from_matches(
            self, matches: list[tuple[ChunkKey, float]]
            ) -> list[MinimalSource]:
        """Load source ranges for ranked chunk matches."""
        sources: list[MinimalSource] = []
        for chunk_key, _score in matches:
            if not isinstance(chunk_key, tuple):
                raise RagError("Database search returned an invalid chunk key")
            chunk = self.__database.get_chunk(*chunk_key)
            sources.append(MinimalSource.model_construct(
                file_path=self.__source_path(chunk.file_path),
                first_character_index=chunk.start,
                last_character_index=chunk.end,
            ))
        return sources

    def search_dataset(
            self,
            dataset_path: Path,
            k: int,
            save_directory: Path = Path("data/dataset")
            ) -> List[MinimalSearchResults]:
        """
            Read a given dataset containing User request and
                search the top K chunks to answers each request and
                return a list of MinimalSearchResults

            Parameters:
                dataset_path: Path | the file path to the file containing
                    the user request
                k: int | the number of chunks retrieved to answer a question
                save_directory: Path | Path to the folder where

            Return:
                List of MinimalSearchResults object
        """
        dataset_file = load_json_file(dataset_path)
        dataset: List[UnansweredQuestion] = [
                UnansweredQuestion.model_construct(
                    question=q["question"], question_id=q["question_id"]
                )
                for q in dataset_file["rag_questions"]
            ]
        if self.__embedding_enabled:
            return [
                MinimalSearchResults.model_construct(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=self.search(question.question, k),
                )
                for question in dataset
            ]
        return self.__search_bm25_dataset(dataset, k)

    def __search_bm25_dataset(
            self, dataset: List[UnansweredQuestion], k: int
            ) -> List[MinimalSearchResults]:
        """Batch uncached BM25 questions and retain their input order."""
        cache_version = self.__get_cache_version()
        results: list[list[MinimalSource] | None] = [
            None for _ in dataset
        ]
        missing_indexes: list[int] = []
        for index, question in enumerate(dataset):
            cached = self.__cache.get_search_result(
                question.question, k, cache_version
            )
            if cached is None:
                missing_indexes.append(index)
            else:
                results[index] = cached

        print(f"start searching: {time.perf_counter() - self.start}")
        query_tokens = [
            [dataset[index].question] for index in missing_indexes
        ]
        print(f"end searching: {time.perf_counter() - self.start}")
        matches_by_query = self.__bm25.search_many(query_tokens, k)
        for index, matches in zip(
                missing_indexes, matches_by_query, strict=True):
            question = dataset[index]
            sources = self.__sources_from_matches(matches)
            results[index] = sources
            self.__cache.store_search_result(
                question.question, k, cache_version, sources
            )

        completed: List[MinimalSearchResults] = []
        for index, question in enumerate(dataset):
            result_sources = results[index]
            if result_sources is None:
                raise RuntimeError("Dataset search result was not populated")
            completed.append(MinimalSearchResults.model_construct(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=result_sources,
            ))
        return completed

    def answer(
            self,
            query: str,
            k: int = TOP_K) -> MinimalAnswer:
        """
            Generate an Answer to a User Query with SLM using
                the contest retrieved for this question.
        """
        cache_version = self.__get_cache_version()
        cached = self.__cache.get_answer(query, k, cache_version)
        if cached is not None:
            print(cached.answer)
            return cached
        search_result = self.search(query, k)
        search = MinimalSearchResults.model_construct(
            question_id="",
            question=query,
            retrieved_sources=search_result,
        )
        answer = self.__generate_answer(search)
        self.__cache.store_answer(query, k, cache_version, answer)
        print(answer.answer)
        return answer

    def answer_dataset(
            self,
            student_search_results_path: str,
            save_directory: str) -> None:
        """
            Answer to a whole dataset of question and
                store the response in a given directory

            Parameters:
                student_search_results_path: str | path to the questions
                    dataset
                save_directory: str | path to the directory
        """
        data: dict = load_json_file(Path(student_search_results_path))
        if not data:
            return None
        search = [
            MinimalSearchResults.model_validate(result)
            for result in data["search_results"]
        ]
        output_path = self.__answer_output_path(Path(save_directory))
        partial_path = output_path.with_name(
            f"{output_path.stem}.partial{output_path.suffix}"
        )
        answers_by_id = self.__load_partial_answers(partial_path)

        if self.__model is None:
            self.__model = SLM(Small_LLM_Model())

        builder = self.__model.build_batch_builder()
        remaining = [
            result for result in search
            if result.question_id not in answers_by_id
        ]

        for batch in builder.build_batches(remaining):
            for answer in self.__model.generate_batch(batch):
                answers_by_id[answer.question_id] = answer
            ordered = [
                answers_by_id[result.question_id]
                for result in search
                if result.question_id in answers_by_id
            ]
            print(ordered)
            create_answer_json_file(
                partial_path, ordered, data.get("k", TOP_K)
            )
        answers = [answers_by_id[result.question_id] for result in search]
        create_answer_json_file(output_path, answers, data.get("k", TOP_K))
        if partial_path.exists():
            partial_path.unlink()

    def evaluate(
            self,
            student_search_results_path: str,
            dataset_path: str) -> None:
        ...

    def __synchronize(self) -> None:
        """Synchronize the corpus and reload BM25 when it changes."""
        changed = self.__database.synchronize_corpus(self.__corpus)
        if changed:
            Indexor(
                self.__database,
                self.__get_embedder()
                if self.__embedding_enabled else None,
            ).generate_chunks(self.__corpus, include_existing=False)
            self.__database.refresh_bm25_metadata()
            self.__bm25 = DatabaseBM25Index(self.__database)

    def __get_embedder(self) -> Embedder:
        """Create and retain the embedder used by indexing runs."""
        if not self.__embedding_enabled:
            raise RagError("Embedding is disabled for this RAG instance")
        if self.__embedder is None:
            self.__embedder = Embedder()
        return self.__embedder

    def __get_cache_version(self) -> str:
        """Include retrieval and embedding versions in cached results."""
        database_version = self.__database.get_database_version()
        mode = "embedding" if self.__embedding_enabled else "bm25"
        return f"{database_version}:{RETRIEVAL_CACHE_VERSION}:{mode}"

    @staticmethod
    def __source_path(file_path: Path) -> str:
        """Return a project-relative source path when it is under the cwd."""
        resolved_path = file_path.resolve()
        try:
            return resolved_path.relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return str(resolved_path)

    def debug_db(self) -> None:
        """ Debug function to check what is stored into the db """
        print("[DATABASE INDEX DEBUGGING]")
        print("BM25 postings remain persisted in SQLite and are query-loaded.")

    def __generate_answer(
            self,
            search_result: List[MinimalSearchResults]
            ) -> MinimalAnswer:
        """
            Generate a MinimalAnswer Object with the retrieved Source
                for a given query
        """
        if self.__model is None:
            self.__model = SLM(Small_LLM_Model())
        generated_answer = self.__model.generate_response(
                search_result.retrieved_sources,
                search_result.question
                )
        return MinimalAnswer.model_construct(
            question_id=search_result.question_id,
            question=search_result.question,
            retrieved_sources=search_result.retrieved_sources,
            answer=generated_answer,
        )

    @staticmethod
    def __answer_output_path(path: Path) -> Path:
        """Resolve an answer file path from a file or output directory."""
        if path.suffix.lower() == ".json":
            return path
        return path / "dataset_answer.json"

    @staticmethod
    def __load_partial_answers(path: Path) -> dict[str, MinimalAnswer]:
        """Load valid checkpoint answers, ignoring an absent checkpoint."""
        if not path.exists():
            return {}
        try:
            data = load_json_file(path)
            return {
                answer.question_id: answer
                for answer in (
                    MinimalAnswer.model_validate(item)
                    for item in data.get("answer_response", [])
                )
            }
        except (OSError, KeyError, TypeError, ValueError):
            return {}
