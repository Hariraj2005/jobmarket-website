"""Download Hacker News "Who is hiring?" posts and count skill mentions per month."""
import pandas as pd
from datasets import load_dataset

from config import DATA_DIR
from src.skills import extract_skills

MIN_POSTS = 50  # months with fewer posts are too noisy (or incomplete)


def flatten(raw):
    """One row per job post, from one row per monthly thread."""
    hiring = raw[raw["type"].astype(str).str.lower() == "permanent"]
    if hiring.empty:
        raise ValueError(f"No hiring rows. 'type' values found: {raw['type'].unique()[:10]}")
    rows = []
    for month, comments in zip(hiring["month"], hiring["comments"]):
        for c in comments:
            if c and c.get("text"):
                rows.append((str(month), c.get("id"), c["text"]))
    posts = pd.DataFrame(rows, columns=["month", "id", "text"])
    posts["month"] = pd.to_datetime(posts["month"], format="mixed").dt.strftime("%Y-%m")
    return posts.drop_duplicates(subset=["month", "text"])


def monthly_share(posts, min_posts=MIN_POSTS):
    """Table: rows are months, columns are skills, values are % of posts."""
    found = posts["text"].map(extract_skills)
    pairs = pd.DataFrame({"month": posts["month"], "skill": found}).explode("skill").dropna()
    totals = posts.groupby("month").size()
    counts = pairs.groupby(["month", "skill"]).size().unstack(fill_value=0)
    counts = counts.reindex(totals.index, fill_value=0)
    share = 100 * counts.div(totals, axis=0)
    return share[totals >= min_posts].sort_index()


def main():
    DATA_DIR.mkdir(exist_ok=True)
    data = load_dataset("brusic/hacker-news-who-is-hiring-posts")
    raw = pd.concat([split.to_pandas() for split in data.values()], ignore_index=True)
    posts = flatten(raw)
    share = monthly_share(posts)
    share.to_csv(DATA_DIR / "hn_monthly_share.csv", index_label="month")
    print(f"Posts: {len(posts):,}")
    print(f"Months kept: {len(share)} ({share.index[0]} to {share.index[-1]})")


if __name__ == "__main__":
    main()
