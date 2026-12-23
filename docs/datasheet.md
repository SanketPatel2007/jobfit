# Datasheet: JobFit job corpus

_Fill this in after running `python scripts/prepare_data.py`. It prints the size table for you._

## Source
- Dataset: LinkedIn Job Postings 2023–24 (Kaggle, arshkon)
- URL: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings
- Downloaded on: YYYY-MM-DD
- Licence (copied from the Kaggle page):

## Size
| Step | Rows |
| --- | --- |
| Raw posts | |
| Tech and data titles | |
| Usable title and description | |
| After exact duplicates | |
| After near duplicates | |
| Saved | |

## Cleaning steps
1. Keep posts whose title matches the tech rule in `src/jobfit/data.py`.
2. Remove HTML tags and extra spaces, drop descriptions under 30 words.
3. Drop posts with the same description, keeping the earliest.
4. Drop posts with an estimated Jaccard similarity of 0.8 or more (5-word shingles, MinHash).

## How "tech and data role" is defined
- By the title only: `TECH_TITLE` must match and `NOT_TECH_TITLE` must not.

## Known biases and gaps
- Geography:
- Time period:
- Seniority mix:
- Other:

## What it must not be used for
-
