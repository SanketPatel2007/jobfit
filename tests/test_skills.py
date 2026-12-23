import pytest

from jobfit.skills import build_vocab, extract_skills, learn_url, skill_coverage, tokenise

VOCAB = build_vocab()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Python, SQL and sklearn.", {"Python", "SQL", "Scikit-learn"}),
        ("C++ and C# but not plain", {"C++", "C#"}),
        ("React Native apps", {"React Native"}),
        ("Node.js with CI/CD", {"Node.js", "CI/CD"}),
        ("Languages: R, C, Go, Java", {"R", "C", "Go", "Java"}),
        ("R&D team, Series C startup, go to market, excel in teams", set()),
        ("We use Spark and Excel.", {"Apache Spark", "Excel"}),
        ("", set()),
    ],
)
def test_extract_skills(text, expected):
    assert extract_skills(text, VOCAB) == expected


def test_tokenise_keeps_technical_names():
    assert tokenise("C++, .NET and Python.") == ["c++", ".net", "and", "python"]


def test_coverage_trusts_long_lists_more():
    ten = {str(i) for i in range(10)}
    assert skill_coverage(ten, ten) > skill_coverage({"a"}, {"a"}) > 0.5
    assert skill_coverage(set(), set()) == 0.5


def test_learn_url_escapes_the_skill_name():
    assert "C%2B%2B" in learn_url("C++")


def test_esco_adds_phrases_but_not_single_words(tmp_path):
    csv = (
        "preferredLabel,altLabels\n"
        'query languages,"data query languages\nquerying"\n'
        "communication,\n"
    )
    (tmp_path / "skills_en.csv").write_text(csv)
    vocab = build_vocab(tmp_path)
    assert extract_skills("data query languages", vocab) == {"query languages"}
    assert extract_skills("communication and querying", vocab) == set()
