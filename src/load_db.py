"""Clean the raw CSV and load it into SQLite (tables: jobs, job_skills)."""
import ast
import sqlite3

import pandas as pd

from config import DB_PATH, RAW_CSV

# column in the CSV -> column in our database
COLUMNS = {
    "job_title_short": "role",
    "job_title": "title",
    "company_name": "company",
    "job_location": "location",
    "job_country": "country",
    "job_schedule_type": "employment_type",
    "job_posted_date": "posted_date",
    "salary_year_avg": "salary_usd",
    "job_skills": "skills",
}
DUPLICATE_KEY = ["title", "company", "location", "posted_date"]


def parse_skills(value):
    """Turn the text "['python', 'sql']" into a clean, unique list."""
    if not isinstance(value, str):
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    return sorted({str(s).strip().lower() for s in items if str(s).strip()})


def clean(raw):
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing columns {missing}. Found: {list(raw.columns)}")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["posted_date"] = pd.to_datetime(df["posted_date"], errors="coerce")
    df = df.dropna(subset=["role", "title", "posted_date"])
    df = df.drop_duplicates(subset=DUPLICATE_KEY).reset_index(drop=True)
    df["posted_date"] = df["posted_date"].dt.strftime("%Y-%m-%d")
    df["salary_usd"] = pd.to_numeric(df["salary_usd"], errors="coerce")  # keep blanks blank
    df.insert(0, "job_id", df.index + 1)
    return df


def split_skills(df):
    """One row per (job, skill), so job counts are never inflated."""
    pairs = df.assign(skill=df["skills"].map(parse_skills))[["job_id", "skill"]]
    return pairs.explode("skill").dropna().reset_index(drop=True)


def save(df, skills, db_path):
    con = sqlite3.connect(db_path)
    try:
        df.drop(columns="skills").to_sql("jobs", con, if_exists="replace", index=False)
        skills.to_sql("job_skills", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX idx_skill ON job_skills(skill)")
        con.execute("CREATE INDEX idx_job ON job_skills(job_id)")
        con.commit()
    finally:
        con.close()


def main():
    raw = pd.read_csv(RAW_CSV)
    df = clean(raw)
    skills = split_skills(df)
    save(df, skills, DB_PATH)
    print(f"Raw rows:          {len(raw):,}")
    print(f"Clean jobs:        {len(df):,}")
    print(f"Jobs with salary:  {df['salary_usd'].notna().sum():,}")
    print(f"Date range:        {df['posted_date'].min()} to {df['posted_date'].max()}")
    print("\nTop 10 skills (number of jobs):")
    print(skills["skill"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
