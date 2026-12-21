"""Week 1: load, filter, clean and deduplicate job posts. YOU write this.

Prototype in notebooks/01_load_and_dedup.ipynb first, then move the working
functions here so the app and tests can import them.

Suggested functions (rename freely):
    load_postings(path) -> pd.DataFrame
    filter_tech_roles(df) -> pd.DataFrame
    clean_text(text: str) -> str
    drop_exact_duplicates(df) -> pd.DataFrame
    drop_near_duplicates(df, threshold: float) -> pd.DataFrame

Write a test in tests/ for each one, using a tiny hand-made DataFrame.
"""
