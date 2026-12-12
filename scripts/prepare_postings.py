"""Filter the Kaggle LinkedIn postings to data/analytics roles and extract structured profiles.

Usage:
    python scripts/prepare_postings.py --csv path/to/postings.csv --n 500

Download the CSV (free Kaggle account) from:
    https://www.kaggle.com/datasets/arshkon/linkedin-job-postings   (file: postings.csv)

Output: data/processed/postings.jsonl, one posting per line with its JobProfile.
Extraction results are cached, so re-running is fast and free.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skillbridge.config import settings  # noqa: E402
from skillbridge.extract import extract_job  # noqa: E402
from skillbridge.injection import screen  # noqa: E402
from skillbridge.llm import get_llm  # noqa: E402

TITLE_PATTERN = re.compile(
    r"\b(data (analyst|scientist|engineer)|analytics|business intelligence|bi (analyst|developer)|"
    r"machine learning|quantitative analyst|reporting analyst|insights analyst|operations research)\b",
    re.I,
)


def load_and_filter(csv: Path, n: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(csv, usecols=lambda c: c in {"job_id", "title", "company_name", "location", "description"})
    df = df.dropna(subset=["title", "description"])
    df = df[df["title"].str.contains(TITLE_PATTERN)]
    df = df[df["description"].str.len().between(400, 12000)]
    df = df.drop_duplicates(subset=["title", "company_name"])
    print(f"{len(df):,} data/analytics postings after filtering; sampling {min(n, len(df))}.")
    return df.sample(n=min(n, len(df)), random_state=seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=5250)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge", action="store_true", help="Also run the LLM injection judge on every posting.")
    args = ap.parse_args()

    df = load_and_filter(args.csv, args.n, args.seed)
    rows = df.to_dict("records")

    def work(row: dict) -> dict:
        desc = str(row["description"])
        profile = extract_job(desc, str(row["title"]), str(row.get("company_name") or ""))
        record = {
            "job_id": str(row["job_id"]),
            "title": str(row["title"]),
            "company": str(row.get("company_name") or ""),
            "location": str(row.get("location") or ""),
            "description": desc,
            "profile": profile.model_dump(),
        }
        if args.judge:
            record["injection_screen"] = screen(desc).__dict__
        return record

    out_path = settings.data_dir / "processed" / "postings.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, failures = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, r) for r in rows]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                records.append(fut.result())
            except Exception as exc:  # keep going; report at the end
                failures += 1
                print(f"  extraction failed: {exc}", file=sys.stderr)
            if i % 50 == 0:
                print(f"  {i}/{len(futures)} done")

    records.sort(key=lambda r: r["job_id"])
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    flagged = sum(r["profile"]["contains_instructions_to_ai"] for r in records)
    print(f"Wrote {len(records)} postings to {out_path} ({failures} failures, {flagged} flagged as injection).")
    print("LLM usage:", json.dumps(get_llm().usage.as_dict(), indent=2))


if __name__ == "__main__":
    main()
