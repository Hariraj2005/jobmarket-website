"""Skill, role, salary and skill-gap analysis on data/jobs.db."""
import argparse
import sqlite3

import pandas as pd

from config import DB_PATH
from src.skills import CATEGORY_OF

MIN_SALARY_ROWS = 30  # show no salary figure from fewer postings than this


def top_skills(con, role=None, category=None, limit=10):
    """Skills ranked by the share of job postings that ask for them."""
    where, params = ("WHERE j.role = ?", [role]) if role else ("", [])
    total = con.execute(f"SELECT COUNT(*) FROM jobs j {where}", params).fetchone()[0]
    df = pd.read_sql(
        f"""SELECT s.skill, COUNT(*) AS jobs FROM job_skills s
            JOIN jobs j ON j.job_id = s.job_id {where}
            GROUP BY s.skill ORDER BY jobs DESC, s.skill""", con, params=params)
    if category:
        df = df[df["skill"].map(CATEGORY_OF) == category]
    df = df.head(limit).reset_index(drop=True)
    df["percent"] = (100 * df["jobs"] / max(total, 1)).round(1)
    return df


def salary_by_role(con):
    df = pd.read_sql("SELECT role, salary_usd FROM jobs WHERE salary_usd IS NOT NULL", con)
    out = df.groupby("role")["salary_usd"].agg(postings="count", median_usd="median")
    return out[out["postings"] >= MIN_SALARY_ROWS].sort_values("median_usd", ascending=False)


def skill_gap(con, role, have, limit=10):
    """Compare your skills with the most requested skills for a role."""
    wanted = top_skills(con, role=role, limit=limit)["skill"].tolist()
    have = {s.strip().lower() for s in have}
    return [s for s in wanted if s in have], [s for s in wanted if s not in have]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", nargs="?", default="Data Analyst")
    parser.add_argument("--have", default="", help='your skills, e.g. "python,excel"')
    args = parser.parse_args()
    if not DB_PATH.exists():
        raise SystemExit("data/jobs.db not found. Run: python -m src.load_db")

    con = sqlite3.connect(DB_PATH)
    roles = [r[0] for r in con.execute("SELECT DISTINCT role FROM jobs ORDER BY role")]
    if args.role not in roles:
        raise SystemExit(f"Unknown role. Choose one of: {', '.join(roles)}")

    print(f"\nTop skills for {args.role} (% of postings)")
    print(top_skills(con, role=args.role).to_string(index=False))
    for category in ["programming", "framework", "database"]:
        print(f"\nTop {category} skills, all roles")
        print(top_skills(con, category=category, limit=5).to_string(index=False))
    print("\nMedian yearly salary by role (only postings that state a salary)")
    print(salary_by_role(con).to_string())
    got, missing = skill_gap(con, args.role, args.have.split(","))
    print(f"\nYou have:     {', '.join(got) or '-'}")
    print(f"You need:     {', '.join(missing) or '-'}")
    con.close()


if __name__ == "__main__":
    main()
