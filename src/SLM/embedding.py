from typing import Sequence, cast

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
MODEL_NAME2 = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Create normalized vectors with the configured embedding model."""

    def __init__(self) -> None:
        """Load the embedding model once for reuse across an index run."""
        from sentence_transformers import SentenceTransformer

        self.__model = SentenceTransformer(
            MODEL_NAME2,
            trust_remote_code=False,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode formatted document samples in batches.

        Args:
            texts: Texts to embed as documents.

        Returns:
            One normalized 384-dimensional vector per input text.
        """
        return self.__encode_texts(texts)

    def embed_query(self, query: str) -> list[float]:
        """Encode a user query without a model-specific prompt prefix.

        Args:
            query: User request to embed for semantic search.

        Returns:
            A normalized 384-dimensional query vector.
        """
        query_vector = self.__encode_texts([query])
        return query_vector[0]

    def __encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode text using the shared model instance."""
        if not texts:
            return []
        vectors = cast(
            Sequence[Sequence[float]],
            self.__model.encode(
                texts,
                batch_size=16,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
        )
        return [
            [float(value) for value in vector]
            for vector in vectors
        ]
