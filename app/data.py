"""Read the database, forecast files and model, and shape them for the pages."""
import sqlite3
from functools import lru_cache

import joblib
import pandas as pd

import config
from src.analyze import MIN_SALARY_ROWS, salary_by_role, skill_gap, top_skills


def connect():
    if not config.DB_PATH.exists():
        raise RuntimeError("data/jobs.db not found. Run: python -m src.load_db")
    return sqlite3.connect(config.DB_PATH)


def query(sql, params=()):
    con = connect()
    try:
        return pd.read_sql(sql, con, params=params)
    finally:
        con.close()


def bar(title, labels, values, unit):
    return {"title": title, "labels": list(labels), "values": [float(v) for v in values],
            "unit": unit}


def roles():
    return query("SELECT DISTINCT role FROM jobs ORDER BY role")["role"].tolist()


@lru_cache(maxsize=1)
def overview():
    totals = query("""SELECT COUNT(*) jobs, COUNT(DISTINCT company) companies,
                      MIN(posted_date) first, MAX(posted_date) last FROM jobs""").iloc[0]
    charts = []
    for title, column in [("Most common job roles", "role"), ("Top locations", "location"),
                          ("Top countries", "country"), ("Employment type", "employment_type")]:
        df = query(f"""SELECT {column} AS name, COUNT(*) n FROM jobs
                       WHERE {column} IS NOT NULL GROUP BY {column} ORDER BY n DESC LIMIT 10""")
        charts.append(bar(title, df["name"], df["n"], "Job postings"))
    return {"cards": [("Job postings", f"{totals['jobs']:,}"),
                      ("Companies", f"{totals['companies']:,}")],
            "charts": charts,
            "note": f"Data-related postings from {totals['first']} to {totals['last']}. "
                    "This is historical data, not the live job market."}


@lru_cache(maxsize=1)
def skill_demand():
    con = connect()
    charts = []
    for title, category in [("Top 10 skills", None), ("Programming languages", "programming"),
                            ("Frameworks", "framework"), ("Databases", "database")]:
        df = top_skills(con, category=category)
        charts.append(bar(title, df["skill"], df["percent"], "% of postings"))
    con.close()
    return {"cards": [], "charts": charts, "note": "Share of all postings asking for each skill."}


@lru_cache(maxsize=1)
def salary():
    con = connect()
    by_role = salary_by_role(con)
    con.close()
    stated = query("""SELECT COUNT(salary_usd) s, COUNT(*) n FROM jobs""").iloc[0]
    by_skill = query(
        """SELECT s.skill, j.salary_usd FROM jobs j JOIN job_skills s ON s.job_id = j.job_id
           WHERE j.salary_usd IS NOT NULL""")
    grouped = by_skill.groupby("skill")["salary_usd"].agg(["count", "median"])
    grouped = grouped[grouped["count"] >= MIN_SALARY_ROWS]
    popular = grouped.sort_values("count", ascending=False).head(15).sort_values(
        "median", ascending=False)
    pay = query("SELECT role, salary_usd FROM jobs WHERE salary_usd IS NOT NULL")
    level = pay["role"].str.startswith("Senior").map({True: "Senior title", False: "Other"})
    by_level = pay.groupby(level)["salary_usd"].agg(["count", "median"])
    by_level = by_level[by_level["count"] >= MIN_SALARY_ROWS]
    charts = [bar("By job role", by_role.index, by_role["median_usd"], "Median USD"),
              bar("By skill (15 most common)", popular.index, popular["median"], "Median USD"),
              bar("By seniority (from job title)", by_level.index, by_level["median"],
                  "Median USD")]
    return {"cards": [("Postings with a salary", f"{int(stated['s']):,} of {int(stated['n']):,}")],
            "charts": charts,
            "note": "Only postings that state a yearly salary are used, so treat these as "
                    "indicative. The data has no experience column."}


def prediction(skill=None):
    share_file = config.DATA_DIR / "hn_monthly_share.csv"
    forecast_file = config.DATA_DIR / "forecast.csv"
    if not (share_file.exists() and forecast_file.exists()):
        return {"ready": False}
    share = pd.read_csv(share_file, index_col="month")
    table = pd.read_csv(forecast_file, index_col="skill")
    if skill not in table.index:
        skill = table.index[0]
    end = pd.Period(share.index[-1], freq="M")
    change = (share.tail(12).mean() - share.iloc[-24:-12].mean()).sort_values(ascending=False)
    return {"ready": True, "skill": skill, "skills": table.index.tolist(),
            "months": share.index.tolist(), "history": share[skill].round(2).tolist(),
            "target": str(end + 12), "end": str(end),
            "predicted": round(float(table.loc[skill, "predicted"]), 2),
            "rows": table.reset_index().to_dict("records"),
            "emerging": [(s, round(v, 2)) for s, v in change.head(5).items() if v > 0]}


def career(role=None, have=""):
    all_roles = roles()
    if role not in all_roles:
        role = "Data Analyst" if "Data Analyst" in all_roles else all_roles[0]
    mine = sorted({s.strip().lower() for s in have.split(",") if s.strip()})
    con = connect()
    required = top_skills(con, role=role).to_dict("records")
    got, missing = skill_gap(con, role, mine)
    con.close()
    match = []
    model_file = config.BASE_DIR / "models" / "role_model.joblib"
    if mine and model_file.exists():
        model = joblib.load(model_file)  # our own file, created by src.classify
        known = set(model[0].get_feature_names_out())
        if known & set(mine):
            probs = model.predict_proba(["|".join(mine)])[0]
            match = sorted(zip(model.classes_, probs), key=lambda p: -p[1])[:3]
    return {"roles": all_roles, "role": role, "have": have, "required": required,
            "got": got, "missing": missing, "match": match}
