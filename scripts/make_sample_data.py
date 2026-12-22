"""Create small MADE-UP data so you can try the whole project before downloading anything.

The jobs, companies and resumes are fake. Never report results measured on them.

Run: python scripts/make_sample_data.py
"""

import itertools
import random

import pandas as pd

from jobfit.config import LINKEDIN_DIR, RANDOM_SEED, RESUMES_DIR

ROLES = {
    "Data Scientist": ["Python", "SQL", "Pandas", "scikit-learn", "statistics", "A/B testing"],
    "Machine Learning Engineer": ["Python", "PyTorch", "Docker", "AWS", "MLOps", "NLP"],
    "Data Analyst": ["SQL", "Excel", "Tableau", "Power BI", "statistics", "Python"],
    "Data Engineer": ["Python", "SQL", "Spark", "Airflow", "Kafka", "Snowflake"],
    "Backend Developer": ["Java", "Spring Boot", "PostgreSQL", "microservices", "Docker", "Git"],
    "Frontend Developer": ["JavaScript", "React", "TypeScript", "HTML", "CSS", "Git"],
    "DevOps Engineer": ["Kubernetes", "Terraform", "Jenkins", "Linux", "AWS", "CI/CD"],
}
TASKS = {
    "Data Scientist": "build predictive models and explain the results to product teams",
    "Machine Learning Engineer": "train neural networks and run them reliably in production",
    "Data Analyst": "create dashboards and reports that answer business questions",
    "Data Engineer": "design pipelines that move and transform large amounts of data",
    "Backend Developer": "write the server code and databases behind our web services",
    "Frontend Developer": "build fast and accessible user interfaces for the browser",
    "DevOps Engineer": "automate deployments and keep our cloud servers healthy",
}
LEVELS = ["Internship", "Entry level", "Mid-Senior level"]
COMPANIES = ["Example Labs", "Sample Systems", "Demo Analytics", "Placeholder Tech"]
CITIES = ["Ahmedabad", "Bengaluru", "Pune", "Hyderabad"]


def make_jobs(rng: random.Random) -> pd.DataFrame:
    rows = []
    for role, level, company in itertools.product(ROLES, LEVELS, COMPANIES):
        skills = rng.sample(ROLES[role], 5)
        city = rng.choice(CITIES)
        text = (
            f"<p>{company} is hiring a {role} in {city}.</p> In this role you will {TASKS[role]}. "
            f"You should have hands-on experience with {', '.join(skills[:-1])} and {skills[-1]}. "
            f"Level: {level.lower()}. You will work in a small team, take part in "
            f"code reviews and share what you learn with your colleagues."
        )
        rows.append([role, company, text, city, level])

    rows += [list(row) for row in rows[:5]]  # exact copies, to test deduplication
    rows.append(["Sales Manager", COMPANIES[0], "Sell our products to shops. " * 10, "Pune", None])

    columns = ["title", "company_name", "description", "location", "formatted_experience_level"]
    df = pd.DataFrame(rows, columns=columns)
    df.insert(0, "job_id", [str(1000 + i) for i in range(len(df))])
    df["listed_time"] = range(len(df))
    df["job_posting_url"] = None
    return df


def make_resumes(rng: random.Random) -> pd.DataFrame:
    rows = []
    for role, copy in itertools.product(ROLES, range(2)):
        skills = rng.sample(ROLES[role], 4)
        text = (
            f"Student looking for a {role} role. Projects: I used {skills[0]} and {skills[1]} to "
            f"{TASKS[role]}. Skills: {', '.join(skills)}. Education: B.Tech in Computer Science. "
            f"I enjoy solving problems, learning new tools and working with other people."
        )
        rows.append([f"{role}-{copy}", text, "INFORMATION-TECHNOLOGY"])
    return pd.DataFrame(rows, columns=["ID", "Resume_str", "Category"])


def main() -> None:
    targets = {
        LINKEDIN_DIR / "postings.csv": make_jobs,
        RESUMES_DIR / "Resume.csv": make_resumes,
    }
    for folder in (LINKEDIN_DIR, RESUMES_DIR):
        if any(folder.rglob("*.csv")):
            raise SystemExit(f"{folder} already has data. Nothing was changed.")
    rng = random.Random(RANDOM_SEED)
    for path, make in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        make(rng).to_csv(path, index=False)
        print(f"Wrote made-up data to {path}")


if __name__ == "__main__":
    main()
