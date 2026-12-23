"""Turn texts into vectors whose closeness means similar meaning."""

from functools import lru_cache
from typing import Protocol

import numpy as np

from jobfit.config import EMBED_MODEL

CHUNK_WORDS = 160  # MiniLM reads at most 256 word pieces, so longer text would be cut off


class Encoder(Protocol):
    """Anything with this method can be used as the model (tests use a tiny fake one)."""

    def encode(self, sentences: list[str], **kwargs) -> np.ndarray: ...


@lru_cache(maxsize=1)
def load_model(name: str = EMBED_MODEL) -> Encoder:
    """Load the model once. The first call downloads about 90 MB."""
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    return SentenceTransformer(name, device="cpu")


def split_into_chunks(text: str, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)] or [""]


def normalise_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product equals cosine similarity."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(lengths, 1e-12)).astype("float32")


def embed_texts(texts: list[str], model: Encoder, show_progress: bool = False) -> np.ndarray:
    """Embed each text as the average of its chunks. Returns shape (len(texts), dim)."""
    chunks: list[str] = []
    owner: list[int] = []  # owner[j] says which text chunk j came from
    for i, text in enumerate(texts):
        pieces = split_into_chunks(text)
        chunks.extend(pieces)
        owner.extend([i] * len(pieces))

    chunk_vectors = np.asarray(
        model.encode(chunks, batch_size=64, show_progress_bar=show_progress), dtype="float32"
    )
    chunk_vectors = normalise_rows(chunk_vectors)

    sums = np.zeros((len(texts), chunk_vectors.shape[1]), dtype="float32")
    np.add.at(sums, owner, chunk_vectors)
    return normalise_rows(sums)  # the direction of a sum and of an average is the same
