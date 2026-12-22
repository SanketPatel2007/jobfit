"""Find skills in a text and compare the skills of a resume and a job."""

import re
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd

from jobfit.skills_list import LEARN_LINKS, SKILLS

MAX_WORDS = 5  # the longest skill phrase we look for

# These names are also ordinary words or letters, so capitals and context matter.
CASE_SENSITIVE_RULES: dict[str, re.Pattern] = {
    "R": re.compile(r"(?<![\w&.'/-])R(?![\w&'-]|\.\w)"),
    "C": re.compile(r"(?<![\w&.'-])(?<!Series )(?<!Vitamin )C(?![\w+#&'-]|\.\w)"),
    "Go": re.compile(r"\bGolang\b|\bgolang\b|\bGo(?=\s*[,/;)])"),
    "Excel": re.compile(r"\bExcel\b(?! (?:in|at)\b)"),
    "Apache Spark": re.compile(r"\bSpark\b"),
}


def tokenise(text: str) -> list[str]:
    """Split into lowercase words but keep names such as c++, c# and node.js whole."""
    words = re.findall(r"[a-z0-9+#.]+", text.lower())
    words = [w.rstrip(".") for w in words]  # "python." at the end of a sentence
    return [w for w in words if w]


def build_vocab(esco_dir: Path | None = None) -> dict[tuple[str, ...], str]:
    """Return a lookup table: tuple of words -> display name of the skill."""
    vocab: dict[tuple[str, ...], str] = {}
    for name, aliases in SKILLS.items():
        for phrase in [name, *aliases]:
            vocab[tuple(tokenise(phrase))] = name

    if esco_dir is not None:
        for name, aliases in load_esco(esco_dir).items():
            for phrase in [name, *aliases]:
                key = tuple(tokenise(phrase))
                # One-word and one-letter ESCO labels cause many false matches.
                if 2 <= len(key) <= MAX_WORDS:
                    vocab.setdefault(key, name)  # our own list wins
    return vocab


def load_esco(esco_dir: Path) -> dict[str, list[str]]:
    """Read skill names and synonyms from the ESCO CSV download."""
    esco_dir = Path(esco_dir)
    # The digital collection is the ICT part of ESCO, so prefer it when it is there.
    for filename in ("digitalSkillsCollection_en.csv", "skills_en.csv"):
        found = sorted(esco_dir.rglob(filename))
        if found:
            df = pd.read_csv(found[0], usecols=["preferredLabel", "altLabels"], dtype=str)
            df = df.dropna(subset=["preferredLabel"]).fillna("")
            return {
                name: [a.strip() for a in re.split(r"[\n|]", alts) if a.strip()]
                for name, alts in zip(df["preferredLabel"], df["altLabels"], strict=True)
            }
    raise FileNotFoundError(f"No ESCO skills CSV under {esco_dir}. See data/README.md.")


def extract_skills(text: str, vocab: dict[tuple[str, ...], str]) -> set[str]:
    """Return the display names of all skills found in a text.

    At each word, try the longest phrase first. That way "react native" is one
    skill and does not also count as "react".
    """
    words = tokenise(text)
    found: set[str] = set()
    i = 0
    while i < len(words):
        for size in range(min(MAX_WORDS, len(words) - i), 0, -1):
            name = vocab.get(tuple(words[i : i + size]))
            if name:
                found.add(name)
                i += size
                break
        else:  # no phrase starts here, move on by one word
            i += 1

    found.update(name for name, rule in CASE_SENSITIVE_RULES.items() if rule.search(text))
    return found


def skill_coverage(resume_skills: set[str], job_skills: set[str]) -> float:
    """Share of the job's skills that the resume has, pulled towards 0.5 for short lists.

    Matching 1 of 1 skills is weaker evidence than matching 10 of 10. Adding one
    imaginary hit and one imaginary miss (Laplace smoothing) reflects that.
    """
    return (len(resume_skills & job_skills) + 1) / (len(job_skills) + 2)


def learn_url(skill: str) -> str:
    """A free tutorial for a skill, or a search link if we have no hand-picked one."""
    fallback = f"https://www.youtube.com/results?search_query={quote_plus(skill + ' tutorial')}"
    return LEARN_LINKS.get(skill, fallback)
