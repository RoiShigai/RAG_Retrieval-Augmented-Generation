from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
MODEL_NAME2 = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Create normalized vectors with the configured embedding model."""

    def __init__(self) -> None:
        """Load the model on CUDA, OpenVINO, or the PyTorch CPU backend."""
        from sentence_transformers import SentenceTransformer
        import torch

        self.__model: Any = None
        try:
            if torch.cuda.is_available():
                self.__model = SentenceTransformer(
                    MODEL_NAME2,
                    device="cuda",
                    model_kwargs={"torch_dtype": torch.float16},
                    trust_remote_code=False,
                )
                self.__verify_model(self.__model)
                print("Embedding device: CUDA")
                return
        except Exception as error:
            self.__model = None
            print(f"CUDA embedding setup failed: {error}")

        try:
            self.__model = SentenceTransformer(
                MODEL_NAME2,
                backend="openvino",
                trust_remote_code=False,
            )
            self.__verify_model(self.__model)
            print("Embedding device: OpenVINO")
            return
        except Exception as error:
            self.__model = None
            print(f"OpenVINO embedding setup failed: {error}")

        self.__model = SentenceTransformer(
            MODEL_NAME2,
            device="cpu",
            trust_remote_code=False,
        )
        self.__verify_model(self.__model)
        print("Embedding device: CPU")

    @staticmethod
    def __verify_model(model: Any) -> None:
        """Run a small inference to verify the selected backend."""
        vectors = model.encode(
            ["embedding backend check"],
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if np.asarray(vectors).shape != (1, 384):
            raise RuntimeError("Embedding backend returned an invalid shape")

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode formatted document samples in batches.

        Args:
            texts: Texts to embed as documents.

        Returns:
            One normalized 384-dimensional vector per input text.
        """
        return self.__encode_texts(texts)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Encode a user query without a model-specific prompt prefix.

        Args:
            query: User request to embed for semantic search.

        Returns:
            A normalized 384-dimensional query vector.
        """
        query_vector = self.__encode_texts([query])
        return cast(NDArray[np.float32], query_vector[0])

    def __encode_texts(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode text using the shared model instance."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        vectors = self.__model.encode(
            texts,
            batch_size=384,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(NDArray[np.float32], np.asarray(vectors, dtype=np.float32))
