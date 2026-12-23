"""Download the real job-postings dataset once and save it as CSV."""
from datasets import load_dataset

from config import DATA_DIR, RAW_CSV


def main():
    DATA_DIR.mkdir(exist_ok=True)
    data = load_dataset("lukebarousse/data_jobs", split="train")
    data.to_pandas().to_csv(RAW_CSV, index=False)
    print(f"Saved {len(data):,} rows to {RAW_CSV}")


if __name__ == "__main__":
    main()
