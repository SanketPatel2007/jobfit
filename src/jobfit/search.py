"""Build, save, load and query the job index (offline step 2)."""

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from jobfit.embeddings import Encoder, embed_texts
from jobfit.skills import extract_skills


@dataclass
class JobIndex:
    """Everything the app needs. Row i means the same job in all three parts."""

    jobs: pd.DataFrame
    vectors: faiss.Index
    title_vectors: np.ndarray
    model_name: str
    uses_esco: bool = False  # the resume must be read with the same skill list as the jobs


def build_index(
    jobs: pd.DataFrame, model: Encoder, model_name: str, vocab: dict, uses_esco: bool = False
) -> JobIndex:
    jobs = jobs.reset_index(drop=True).copy()
    jobs["skills"] = [sorted(extract_skills(d, vocab)) for d in jobs["description"]]

    texts = (jobs["title"] + ". " + jobs["description"]).tolist()
    job_vectors = embed_texts(texts, model, show_progress=True)
    title_vectors = embed_texts(jobs["title"].tolist(), model)

    # Inner product on length-1 vectors is cosine similarity. "Flat" means exact search.
    index = faiss.IndexFlatIP(job_vectors.shape[1])
    index.add(job_vectors)
    return JobIndex(jobs, index, title_vectors, model_name, uses_esco)


def save_index(index: JobIndex, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    index.jobs.to_parquet(folder / "jobs.parquet", index=False)
    faiss.write_index(index.vectors, str(folder / "jobs.faiss"))
    np.save(folder / "titles.npy", index.title_vectors)
    meta = {"model_name": index.model_name, "uses_esco": index.uses_esco}
    (folder / "meta.json").write_text(json.dumps(meta))


def load_index(folder: Path) -> JobIndex:
    folder = Path(folder)
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"No index in {folder}. Run scripts/build_index.py first.")
    meta = json.loads((folder / "meta.json").read_text())
    index = JobIndex(
        jobs=pd.read_parquet(folder / "jobs.parquet"),
        vectors=faiss.read_index(str(folder / "jobs.faiss")),
        title_vectors=np.load(folder / "titles.npy"),
        model_name=meta["model_name"],
        uses_esco=meta["uses_esco"],
    )
    if not len(index.jobs) == index.vectors.ntotal == len(index.title_vectors):
        raise ValueError("The index files do not match each other. Rebuild the index.")
    return index


def search(index: JobIndex, query_vector: np.ndarray, k: int = 100) -> tuple[np.ndarray, ...]:
    """Return (cosine similarities, row numbers) of the k closest jobs, best first."""
    k = min(k, index.vectors.ntotal)
    scores, rows = index.vectors.search(query_vector.reshape(1, -1).astype("float32"), k)
    return scores[0], rows[0]
