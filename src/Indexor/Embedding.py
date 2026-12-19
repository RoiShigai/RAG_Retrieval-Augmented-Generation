"""Embedding interfaces and the configured 384-dimensional model."""

from typing import Protocol, Sequence, cast

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


class DocumentEmbedder(Protocol):
    """Describe the normalized document-embedding operation."""

    def embed_documents(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Return one embedding vector for each input text.

        Args:
            texts: Text segments to encode.

        Returns:
            One 384-dimensional vector per input.
        """


class RAGEmbedder(DocumentEmbedder, Protocol):
    """Describe an embedder that supports indexing and query search."""

    def embed_query(self, query: str) -> Sequence[float]:
        """Return a normalized 384-dimensional vector for one query.

        Args:
            query: User request to encode.

        Returns:
            One normalized query vector.
        """


class SentenceTransformerEmbedder:
    """Encode document text using the project's MiniLM model."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Load a SentenceTransformer model.

        Args:
            model_name: Hugging Face model identifier to load.
        """
        import sentence_transformers

        self.__model = sentence_transformers.SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Return normalized 384-dimensional vectors for document segments.

        Args:
            texts: Text segments to encode.

        Returns:
            One normalized vector per input segment.
        """
        if not texts:
            return []
        vectors = self.__model.encode(
            texts,
            batch_size=384,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(Sequence[Sequence[float]], vectors)

    def embed_query(self, query: str) -> Sequence[float]:
        """Return a normalized vector for a user query.

        Args:
            query: User request to encode.

        Returns:
            One normalized 384-dimensional vector.
        """
        vectors = self.__model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(Sequence[float], vectors[0])
