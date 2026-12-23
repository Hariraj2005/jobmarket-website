"""Shared settings used by every module."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV = DATA_DIR / "data_jobs.csv"
DB_PATH = DATA_DIR / "jobs.db"
