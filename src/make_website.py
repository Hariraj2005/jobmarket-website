"""Build a small copy of the project, ready to upload for hosting, in website/."""
import shutil
import sqlite3
from importlib.metadata import version

import pandas as pd

from config import BASE_DIR, DATA_DIR, DB_PATH

SAMPLE = 50_000
PACKAGES = ["flask", "pandas", "scikit-learn", "joblib", "gunicorn"]


def sample_db(source, target, size=SAMPLE):
    """Copy a random sample of jobs and their skills into a new database."""
    src = sqlite3.connect(source)
    jobs = pd.read_sql("SELECT * FROM jobs", src)
    jobs = jobs.sample(min(size, len(jobs)), random_state=42)
    skills = pd.read_sql("SELECT job_id, skill FROM job_skills", src)
    skills = skills[skills["job_id"].isin(jobs["job_id"])]
    src.close()
    out = sqlite3.connect(target)
    jobs.to_sql("jobs", out, index=False)
    skills.to_sql("job_skills", out, index=False)
    out.execute("CREATE INDEX idx_skill ON job_skills(skill)")
    out.execute("CREATE INDEX idx_job ON job_skills(job_id)")
    out.commit()
    out.close()
    return len(jobs)


def main(root=BASE_DIR, data_dir=DATA_DIR, db_path=DB_PATH):
    site = root / "website"
    if site.exists():
        shutil.rmtree(site)
    skip = shutil.ignore_patterns("__pycache__")
    for folder in ["app", "src"]:
        shutil.copytree(root / folder, site / folder, ignore=skip)
    shutil.copy(root / "config.py", site)
    (site / "data").mkdir()
    (site / "models").mkdir()
    count = sample_db(db_path, site / "data" / "jobs.db")
    for name in ["hn_monthly_share.csv", "forecast.csv"]:
        shutil.copy(data_dir / name, site / "data" / name)
    shutil.copy(root / "models" / "role_model.joblib", site / "models")

    page = site / "app" / "templates" / "base.html"
    note = (f'<p class="container text-muted small">Online demo: figures use a random sample '
            f'of {count:,} job postings from 2023.</p>\n</body>')
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", note), encoding="utf-8")

    lines = []
    for name in PACKAGES:
        # gunicorn runs only on the server, so it is not installed on Windows
        lines.append(name if name == "gunicorn" else f"{name}=={version(name)}")
    (site / "requirements.txt").write_text("\n".join(lines) + "\n")
    (site / ".python-version").write_text("3.12\n")

    print(f"Created {site} with {count:,} jobs. Files over 20 MB:")
    big = [p for p in site.rglob("*") if p.is_file() and p.stat().st_size > 20_000_000]
    print("\n".join(f"  {p.name}: {p.stat().st_size / 1e6:.0f} MB" for p in big) or "  none")


if __name__ == "__main__":
    main()
