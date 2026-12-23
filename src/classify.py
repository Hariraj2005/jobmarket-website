"""Predict a job role from its skills: TF-IDF + Logistic Regression or Random Forest."""
import sqlite3

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from config import BASE_DIR, DB_PATH

MODEL_PATH = BASE_DIR / "models" / "role_model.joblib"
SAMPLE = 100_000


def split_tokens(text):
    return text.split("|")


def load(con):
    df = pd.read_sql(
        """SELECT j.role, j.company, GROUP_CONCAT(s.skill, '|') AS skills
           FROM jobs j JOIN job_skills s ON s.job_id = j.job_id
           GROUP BY j.job_id""", con)
    # seniority cannot be read from a skill list, so merge "Senior X" into "X"
    df["role"] = df["role"].str.replace("Senior ", "", regex=False)
    df["company"] = df["company"].fillna("unknown")
    return df.sample(min(len(df), SAMPLE), random_state=42).reset_index(drop=True)


def group_split(df, size):
    """A company goes entirely to one side, which limits leakage from reposted ads."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=42)
    a, b = next(splitter.split(df, groups=df["company"]))
    return df.iloc[a], df.iloc[b]


def build(model):
    return make_pipeline(TfidfVectorizer(analyzer=split_tokens), model)


def train(df):
    rest, test = group_split(df, 0.15)
    fit, valid = group_split(rest, 0.18)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=25, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=42),
    }
    scores = {}
    for name, model in candidates.items():
        pipe = build(model).fit(fit["skills"], fit["role"])
        scores[name] = f1_score(valid["role"], pipe.predict(valid["skills"]), average="macro")
        print(f"validation macro F1, {name}: {scores[name]:.3f}")
    best = max(scores, key=scores.get)
    final = build(candidates[best]).fit(rest["skills"], rest["role"])
    dummy = build(DummyClassifier(strategy="most_frequent")).fit(rest["skills"], rest["role"])
    base = f1_score(test["role"], dummy.predict(test["skills"]), average="macro")
    print(f"\nChosen: {best}. Baseline (always guess the commonest role) macro F1: {base:.3f}")
    print(classification_report(test["role"], final.predict(test["skills"]), zero_division=0))
    return final


def main():
    con = sqlite3.connect(DB_PATH)
    df = load(con)
    con.close()
    print(f"Training on {len(df):,} jobs that list skills")
    model = train(df)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    # import by module name so the saved model can be loaded by other programs
    from src.classify import main as run
    run()
