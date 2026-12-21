# JobFit: Resume-to-Job Matching Engine

> Upload a resume, get a ranked list of real tech and data job posts, a match score for each,
> the reasons behind it, and the skills you are missing, with free learning links.

![CI](https://github.com/sanketpatel2007/jobfit/actions/workflows/ci.yml/badge.svg)

**Status:** 🚧 Week 1, data loading and deduplication. Live demo: _coming in week 7_.

<!-- TODO (week 7): add a demo GIF here -->

## How it works

JobFit uses two-stage retrieval, the pattern real search and recommendation systems use.

```
OFFLINE (once)   job posts ─► clean + dedup ─► extract skills (ESCO) ─► embed ─► FAISS index

ONLINE (per resume)
  resume PDF ─► text ─► skills + embedding ─► FAISS top 100 ─► re-rank ─► top 10
                                                                          + score, reasons
                                                                          + missing skills
```

<!-- TODO: replace with a proper architecture diagram -->

## Results

Measured on a hand-labelled test set of resume-job pairs (grades 0 to 3), with 95% bootstrap
confidence intervals. **Numbers are filled in only after they are measured.**

| Method | nDCG@10 | MRR | Recall@50 |
| --- | --- | --- | --- |
| Keyword overlap (Jaccard) | – | – | – |
| TF-IDF + cosine | – | – | – |
| BM25 | – | – | – |
| Embeddings only | – | – | – |
| **Embeddings + re-ranker (JobFit)** | – | – | – |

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
app/          FastAPI backend (api.py) and Streamlit UI (ui.py)
src/jobfit/   the library: data, skills, embeddings, search, rerank, evaluate, pipeline
notebooks/    exploration, one notebook per week
tests/        pytest tests
docs/         datasheet, labelling guide, model card
data/         local only, git-ignored
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install            # or: pip install -r requirements-dev.txt && pip install -e .

make test               # pytest
make lint               # ruff
make api                # http://localhost:8000/docs
make ui                 # http://localhost:8501 (in a second terminal)
```

Or with Docker: `docker compose up --build`.

## Roadmap

- [ ] **Week 1:** load job posts, filter tech roles, remove exact and near duplicates, write the datasheet
- [ ] **Week 2:** skill extraction with ESCO + custom list, measured on hand-tagged sentences
- [ ] **Week 3:** embeddings + FAISS search working in a notebook
- [ ] **Week 4:** labelling guide, label ~50 resumes, baselines (keyword, TF-IDF, BM25)
- [ ] **Week 5:** re-ranker, wire up `jobfit.pipeline.match_resume`
- [ ] **Week 6:** full evaluation, bias probe, error analysis
- [ ] **Week 7:** deploy the demo, demo GIF
- [ ] **Week 8:** polish README, model card, blog post

## Limitations

<!-- TODO: be honest here, for example: mostly US 2023–24 posts, English only, skill list gaps. -->

## Responsible use

JobFit shows a score with its reasons, never a verdict like "you will get this job". Uploaded
resumes are processed in memory and never stored.
