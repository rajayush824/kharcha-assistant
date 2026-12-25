"""Turn chunks into vectors with the local model BAAI/bge-small-en-v1.5.

Loading the model takes several seconds, so load it once per run, and only when there
is work to do.
"""

from typing import Protocol

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384  # numbers per vector; the vector(384) column must match
MAX_TOKENS = 512  # the model silently cuts off anything longer
BATCH_SIZE = 32  # chunks embedded together: faster than one by one


class Embedder(Protocol):
    """What the ingest needs from a model. The tests pass a small fake instead."""

    name: str

    def count_tokens(self, texts: list[str]) -> list[int]: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class BgeEmbedder:
    """The real model, running locally on the CPU."""

    def __init__(self) -> None:
        # Imported here, not at the top: it loads PyTorch, which is slow and only
        # needed when we actually embed.
        from sentence_transformers import SentenceTransformer

        self.name = EMBEDDING_MODEL
        # CPU on purpose: this PyTorch's Apple-GPU (MPS) code crashes on macOS 14.
        self._model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    def count_tokens(self, texts: list[str]) -> list[int]:
        # Counts the 2 special tokens the model adds too, so compare with MAX_TOKENS as is.
        return [len(ids) for ids in self._model.tokenizer(texts)["input_ids"]]

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Normalised (length 1), so cosine similarity = dot product.
        vectors = self._model.encode(
            texts, batch_size=BATCH_SIZE, normalize_embeddings=True
        )
        return vectors.tolist()

    def embed_query(self, question: str) -> list[float]:
        """The vector of one question, to search the chunks with.

        bge offers a prefix for questions ("Represent this sentence for searching
        relevant passages: "). On 5 real questions it didn't help, and once it pushed
        the right chunk out of the top 5, so questions are embedded like
        chunks for now. The eval set showed no gain either.
        """
        return self.embed([question])[0]
