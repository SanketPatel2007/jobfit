# JobFit: Resume-to-Job Matching Engine

> Upload a resume, get a ranked list of real tech and data job posts, a match score for each,
> the reasons behind it, and the skills you are missing, with free learning links.

![CI](https://github.com/sanketpatel2007/jobfit/actions/workflows/ci.yml/badge.svg)

**Status:** the full pipeline works end to end. The results table is empty until the hand grading
is done.

## How it works

JobFit uses two-stage retrieval: a fast search first, then a more careful ranking of the few
jobs that are left.

```
OFFLINE (once)   job posts ─► clean + dedup ─► skills + embeddings ─► FAISS index

ONLINE (per resume)
  resume PDF ─► text ─► skills + embedding ─► FAISS top 100 ─► re-rank ─► top 10
                                                                          + score, reasons
                                                                          + missing skills
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

python scripts/make_sample_data.py    # small made-up data, or download the real data instead
python scripts/prepare_data.py        # clean and deduplicate
python scripts/build_index.py         # skills, embeddings, FAISS (downloads a 90 MB model once)
streamlit run app/ui.py               # http://localhost:8501
```

For the real data, follow [`data/README.md`](data/README.md) and delete the made-up CSV files.

## Results

To be measured on hand-graded resume-job pairs (grades 0 to 3), with 95% bootstrap confidence
intervals. **Numbers are filled in only after they are measured on real data.**

| Method | nDCG@10 | 95% CI | MRR |
| --- | --- | --- | --- |
| Skill overlap (Jaccard) | – | – | – |
| TF-IDF + cosine | – | – | – |
| BM25 | – | – | – |
| Embeddings only | – | – | – |
| JobFit, hand-chosen weights | – | – | – |
| JobFit, trained re-ranker (cross-validated) | – | – | – |

```bash
python scripts/make_label_pairs.py    # choose the pairs to grade
streamlit run app/label.py            # grade them, following docs/labelling_guide.md
python scripts/evaluate.py            # print this table and train the re-ranker
```

Every method ranks the same graded jobs of each resume, so the scores compare methods with each
other. They do not measure how well a method searches the whole job collection.

## Data

| Source | Use | Licence / notes |
| --- | --- | --- |
| [LinkedIn Job Postings 2023–24](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) | Job corpus | Check the Kaggle page |
| [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) | Test resumes | Research use only, not republished |
| [ESCO skills](https://esco.ec.europa.eu/en/use-esco/download) | Skill vocabulary | See ESCO terms |

No data is stored in this repo. See [`data/README.md`](data/README.md) to download it, and
[`docs/datasheet.md`](docs/datasheet.md) for sizes, cleaning steps and known biases.

## Project layout

```
app/          ui.py (main page), api.py (optional FastAPI backend), label.py (grading page)
scripts/      the commands you run, in order: sample data, prepare, index, label pairs, evaluate
src/jobfit/   the library: data, skills, embeddings, search, rerank, resume, pipeline, evaluate
notebooks/    a deduplication exercise (solution in src/jobfit/data.py)
tests/        pytest tests, no downloads needed
docs/         JobFit_Guide.pdf (every line of code explained), datasheet, labelling guide
data/         local only, git-ignored
```

## Other commands

```bash
pytest -q                                   # tests
ruff check . && ruff format --check .       # lint
uvicorn app.api:app --port 8000             # API only, docs at http://localhost:8000/docs
docker compose up --build                   # API + page in containers, after building the index
```

## Limitations

- Skills come from a fixed list. A skill that is not on the list is never found.
- A mentioned skill counts as a skill you have, so "no experience with Java" counts as Java.
- The tech filter looks at the title only. Unusual titles are missed.
- English only. The LinkedIn data covers 2023 and 2024, so many posts are closed.
- Scanned resumes (images) cannot be read.
- The starting weights of the re-ranker are hand-chosen, not learned.

## Responsible use

JobFit shows a score with its reasons, never a verdict like "you will get this job". The code
does not write uploaded resumes to disk.
