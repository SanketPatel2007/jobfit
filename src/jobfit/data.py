"""Load, filter, clean and deduplicate job posts (offline step 1)."""

import html
import re
from pathlib import Path

import pandas as pd
from datasketch import MinHash, MinHashLSH

KEEP_COLUMNS = [
    "job_id",
    "title",
    "company_name",
    "description",
    "location",
    "formatted_experience_level",
    "listed_time",
    "job_posting_url",
]
MIN_DESCRIPTION_WORDS = 30

# A title must match TECH_TITLE and must not match NOT_TECH_TITLE.
TECH_TITLE = re.compile(
    r"(?<!\w)(software|developer|programmer|full[ -]?stack|front[ -]?end|back[ -]?end|devops|sre|"
    r"site reliability|cloud|data (scientist|engineer|analyst|architect|science|analytics)|"
    r"machine learning|deep learning|ml|mlops|ai|artificial intelligence|nlp|computer vision|"
    r"business intelligence|bi (analyst|developer|engineer)|analytics engineer|"
    r"database (administrator|engineer|developer)|cyber ?security|security engineer|"
    r"qa (engineer|analyst|tester)|test automation|android|ios|web developer|"
    r"python|java|javascript|\.net|sql)\b",
    re.IGNORECASE,
)
NOT_TECH_TITLE = re.compile(
    r"\b(sales|account (executive|manager)|recruiter|recruiting|marketing|nurse|"
    r"attorney|counsel|teacher|tutor|data entry)\b",
    re.IGNORECASE,
)


def load_postings(folder: Path) -> pd.DataFrame:
    """Read postings.csv from the Kaggle download and keep only the columns we use."""
    matches = sorted(Path(folder).rglob("postings.csv"))
    if not matches:
        raise FileNotFoundError(f"No postings.csv under {folder}. See data/README.md.")
    # IDs are labels, not quantities, so read them as text.
    df = pd.read_csv(matches[0], dtype={"job_id": str}, low_memory=False)

    missing = {"job_id", "title", "description"} - set(df.columns)
    if missing:
        raise ValueError(f"postings.csv is missing columns: {sorted(missing)}")
    return df.reindex(columns=KEEP_COLUMNS)


def is_tech_role(title: str) -> bool:
    """Decide from the title alone whether a post is a tech or data role."""
    return bool(TECH_TITLE.search(title)) and not NOT_TECH_TITLE.search(title)


def clean_text(text: str) -> str:
    """Remove HTML tags and extra whitespace. Used for display and for embeddings."""
    text = html.unescape(text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise_text(text: str) -> str:
    """Lowercased clean text, used only to compare posts with each other."""
    return clean_text(text).lower()


def drop_unusable(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without a title or with a description too short to match on."""
    df = df.dropna(subset=["job_id", "title", "description"]).copy()
    df["title"] = df["title"].map(clean_text)
    df["description"] = df["description"].map(clean_text)
    long_enough = df["description"].str.split().str.len() >= MIN_DESCRIPTION_WORDS
    return df[long_enough & (df["title"] != "")]


def drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest post for each distinct description."""
    df = df.sort_values(["listed_time", "job_id"]).drop_duplicates("job_id")
    keys = df["description"].map(normalise_text)
    return df[~keys.duplicated(keep="first")]


def shingles(text: str, k: int = 5) -> set[str]:
    """Return the set of overlapping k-word pieces of a text."""
    words = text.split()
    if len(words) <= k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    """Compress a text's shingle set into a short signature."""
    signature = MinHash(num_perm=num_perm)
    signature.update_batch([s.encode("utf8") for s in shingles(text)])
    return signature


def drop_near_duplicates(df: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    """Keep a post only if it is not almost the same as one we already kept.

    LSH returns a few likely matches, so we never compare every pair of posts.
    We then check the estimated Jaccard similarity of those few candidates.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    kept_signatures: dict[str, MinHash] = {}

    for job_id, description in zip(df["job_id"], df["description"], strict=True):
        signature = make_minhash(normalise_text(description))
        candidates = lsh.query(signature)
        if any(signature.jaccard(kept_signatures[c]) >= threshold for c in candidates):
            continue
        lsh.insert(job_id, signature)
        kept_signatures[job_id] = signature

    return df[df["job_id"].isin(set(kept_signatures))]


def prepare_jobs(raw: pd.DataFrame, threshold: float = 0.8) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run every cleaning step and record how many rows survive each one."""
    counts = {"Raw posts": len(raw)}
    # Filter on the title first: it is cheap and removes most rows.
    jobs = raw[raw["title"].fillna("").astype(str).map(is_tech_role)]
    counts["Tech and data titles"] = len(jobs)
    jobs = drop_unusable(jobs)
    counts["Usable title and description"] = len(jobs)
    jobs = drop_exact_duplicates(jobs)
    counts["After exact duplicates"] = len(jobs)
    jobs = drop_near_duplicates(jobs, threshold)
    counts["After near duplicates"] = len(jobs)
    return jobs.reset_index(drop=True), counts
