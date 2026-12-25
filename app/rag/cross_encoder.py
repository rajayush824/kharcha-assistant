"""The real reranker: a small model that reads a question and a chunk together.

It's the model behind rerank() in app/rag/rerank.py. Loading takes a few seconds, so load
it once per run. Scoring 20 chunks takes about 0.4 seconds on an M1 CPU.
"""

import math

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# The exact version we tested, so an update on Hugging Face can't change our results.
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    """Scores texts with MiniLM, running locally on the CPU."""

    def __init__(self) -> None:
        # Imported here, not at the top: it loads PyTorch, which is slow and only
        # needed when we actually rerank.
        from sentence_transformers import CrossEncoder

        self.name = RERANKER_MODEL
        self._model = CrossEncoder(
            RERANKER_MODEL,
            revision=RERANKER_REVISION,
            device="cpu",  # this PyTorch's Apple-GPU (MPS) code crashes on macOS 14
            # Read the file into memory instead of using it straight from the disk. Its
            # numbers start 2 bytes off from where the CPU expects them, and on this Mac
            # PyTorch then gives nan scores or crashes.
            model_kwargs={"disable_mmap": True},
        )

    def score(self, question: str, texts: list[str]) -> list[float]:
        """One score per text, in the same order. Bigger = answers the question better.

        The scores are raw numbers and can be negative. Question + text are cut off
        after 512 tokens. Raises RuntimeError if the model gives nan or infinity.
        """
        if not texts:
            return []

        pairs = [(question, text) for text in texts]
        scores = self._model.predict(pairs, show_progress_bar=False).tolist()
        if not all(math.isfinite(score) for score in scores):
            raise RuntimeError(
                f"The reranker {self.name} gave a broken score: {scores}"
            )
        return scores
