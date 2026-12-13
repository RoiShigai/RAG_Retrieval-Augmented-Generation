from typing import Sequence, cast

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"


class Embedder:
    """Create normalized document vectors with Nomic Embed Text v1.5."""

    def __init__(self) -> None:
        """Load the embedding model once for reuse across an index run."""
        from sentence_transformers import SentenceTransformer

        self.__model = SentenceTransformer(
            MODEL_NAME,
            trust_remote_code=False,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode document text in batches.

        Args:
            texts: Texts to embed as documents.

        Returns:
            One normalized 768-dimensional vector per input text.
        """
        if not texts:
            return []

        document_texts = [f"search_document: {text}" for text in texts]
        vectors = cast(
            Sequence[Sequence[float]],
            self.__model.encode(
                document_texts,
                batch_size=32,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
        )
        return [
            [float(value) for value in vector]
            for vector in vectors
        ]
