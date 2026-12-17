"""Command-line entry point for corpus indexation."""

import argparse
from pathlib import Path

from src.Database.Database import Database
from src.Indexor.Embedding import SentenceTransformerEmbedder
from src.Indexor.Indexor import Indexor


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line options for indexing a corpus.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Build a Tantivy index, optionally with embeddings."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/raw/vllm-0.10.1"),
        help="Corpus directory containing Markdown, Python, and text files.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/processed/rag.db"),
        help="SQLite database file used for chunks and vectors.",
    )
    parser.add_argument(
        "--tantivy-index",
        type=Path,
        default=Path("data/processed/tantivy_index"),
        help="Directory used for the Tantivy index.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2000,
        help="Maximum source characters per chunk.",
    )
    parser.add_argument(
        "--overlap-ratio",
        type=float,
        default=0.1,
        help="Overlap fraction for Markdown and text chunks.",
    )
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Add document vectors; without this, only Tantivy is indexed.",
    )
    return parser


def main() -> None:
    """Run corpus indexation from the parsed command-line options.

    Returns:
        ``None``.
    """
    arguments = build_argument_parser().parse_args()
    embedder = None
    if arguments.embeddings:
        embedder = SentenceTransformerEmbedder()

    database = Database(arguments.database)
    try:
        indexor = Indexor(
            database=database,
            embedder=embedder,
            chunk_size=arguments.chunk_size,
            overlap_ratio=arguments.overlap_ratio,
            tantivy_path=arguments.tantivy_index,
        )
        indexor.generate_chunks(
            arguments.corpus, include_existing=False
        )
        print("Indexation complete")
        print(f"Chunks in database: {database.get_chunk_count()}")
        print(f"Embedding vectors: {database.get_embedding_count()}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
