import pandas as pd
import pytest

from jobfit.data import (
    clean_text,
    drop_near_duplicates,
    is_tech_role,
    normalise_text,
    prepare_jobs,
    shingles,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Data Engineer", True),
        ("Machine Learning Intern", True),
        ("Full-Stack Developer", True),
        ("Senior .NET Lead", True),
        ("Sales Engineer, Cloud", False),
        ("Data Entry Clerk", False),
        ("Registered Nurse", False),
        ("Email Assistant", False),  # "ai" inside a word must not count
    ],
)
def test_is_tech_role(title, expected):
    assert is_tech_role(title) is expected


def test_cleaning_keeps_symbols_and_removes_html():
    assert clean_text("<p>C++ &amp; SQL</p>\n now") == "C++ & SQL now"
    assert clean_text("salary < 10 and > 5") == "salary < 10 and > 5"
    assert normalise_text("  Senior   Data\nEngineer ") == "senior data engineer"


def test_shingles():
    assert shingles("a b c d e f") == {"a b c d e", "b c d e f"}
    assert shingles("too short") == {"too short"}


def test_near_duplicates_are_dropped_but_different_posts_stay():
    words = [f"word{i}" for i in range(200)]
    df = pd.DataFrame(
        {
            "job_id": ["1", "2", "3"],
            "description": [
                " ".join(words),
                " ".join(words[:-1] + ["changed"]),
                " ".join(reversed(words)),
            ],
        }
    )
    assert drop_near_duplicates(df)["job_id"].tolist() == ["1", "3"]


def test_prepare_jobs_counts_every_step():
    long_text = " ".join(f"word{i}" for i in range(50))
    raw = pd.DataFrame(
        {
            "job_id": ["1", "2", "3", "4", "5"],
            "title": ["Data Analyst", "Data Analyst", "Nurse", None, "Data Analyst"],
            "description": [long_text, long_text.upper(), long_text, long_text, "short"],
            "listed_time": [2, 1, 3, 4, 5],
        }
    )
    jobs, counts = prepare_jobs(raw)
    assert list(counts.values()) == [5, 3, 2, 1, 1]
    assert jobs["job_id"].tolist() == ["2"]  # the earliest copy is kept
