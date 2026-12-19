"""Command-line entry point for corpus indexation."""

from pathlib import Path
from RAG import RAG
from Helper.Helper.JsonHandlerLib import create_json_file
import fire
import sys


def index(
        max_chunk_size: int = 2000,
        embedding: bool = True,
        overlap_ratio: float = 0.20,
        ) -> None:
    """Index a corpus using BM25 and, optionally, embeddings.

    Args:
        max_chunk_size: Maximum source characters in a chunk.
        embedding: Enable embedding generation and vector search.
        overlap_ratio: Fraction shared between Markdown and text chunks.
    """
    rag = RAG(
        Path("data/processed/database.db"),
        embedding=embedding,
    )
    rag.index(
        max_chunk_size=max_chunk_size,
        overlap_ratio=overlap_ratio,
    )


def search(query: str, k: int, embedding: bool = False) -> None:
    """Search for the most relevant chunks.

    Args:
        query: User request to search for.
        k: Maximum number of chunks to return.
        embedding: Enable vector search for this request.
    """
    rag = RAG(
        Path("data/processed/database.db"),
        embedding=embedding,
    )
    res = rag.search(query, k)
    print("result:")
    for r in res:
        print(r)


def search_dataset(
        dataset_path: str,
        k: int,
        save_directory: str,
        embedding: bool = False,
        ) -> None:
    """Search a dataset and save its retrieval results.

    Args:
        dataset_path: Path to the questions dataset.
        k: Maximum number of chunks to return per question.
        save_directory: Directory where results are written.
        embedding: Enable vector search for each question.
    """
    print(f"embedding: {embedding}")
    rag = RAG(
        Path("data/processed/database.db"),
        embedding=embedding,
    )
    search_results = rag.search_dataset(
        Path(dataset_path),
        k,
        Path(save_directory)
    )
    create_json_file(
                Path(f"{save_directory}/dataset_answer.json"),
                search_results,
                k,
            )
    print(
            f"Dataset answer saved at '{save_directory}/dataset_answer.json'"
        )


def answer(query: str, k: int, embedding: bool = False) -> None:
    """Answer one request using its retrieved context.

    Args:
        query: User request to answer.
        k: Maximum number of chunks to retrieve.
        embedding: Enable vector search during retrieval.
    """
    rag = RAG(
        Path("data/processed/database.db"),
        embedding=embedding,
    )
    rag.answer(query, k)


def answer_dataset(
        student_search_results_path: str,
        save_directory: str) -> None:
    """
        Generate answers for a dataset,
        Produce StudentSearchResultsAndAnswers JSON file
    """
    rag = RAG(Path("data/processed/database.db"))
    rag.answer_dataset(
        Path(student_search_results_path),
        Path(save_directory)
    )


def evaluate(
        student_search_results_path: str,
        dataset_path: str) -> None:
    ...


def test() -> None:
    rag = RAG(Path("data/processed/database.db"))
    res = rag.search("How to install on linux machine ?", 5)
    for r in res:
        print(r)


try:
    fire.Fire()
except (Exception) as e:
    print(f"Catch {type(e).__name__}: {e}")
    sys.exit()
