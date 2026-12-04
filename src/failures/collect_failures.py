"""Collects solver failures.

Reads reports/solver_benchmark_details.csv and extracts all failed cases (is_correct == False).
Saves them to reports/failed_cases.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-details", type=str, default="./reports/solver_benchmark_details.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    args = parser.parse_args()

    details_path = Path(args.benchmark_details)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not details_path.exists():
        raise FileNotFoundError(
            f"Benchmark details not found at {details_path}. Run solver_benchmark.py first."
        )

    print(f"Loading solver benchmark details from {details_path}...")
    df = pd.read_csv(details_path)

    # Filter for incorrect predictions
    failed_df = df[~df["is_correct"].astype(bool)].copy()
    
    print(f"Total benchmark samples: {len(df)}")
    print(f"Total failed samples   : {len(failed_df)}")
    
    # Save collected failures
    out_path = out_dir / "failed_cases.csv"
    failed_df.to_csv(out_path, index=False)
    print(f"Wrote failed cases to {out_path}")

    # Print summary of failures by category
    print("\nFailure Counts by Category:")
    cat_counts = failed_df["category"].value_counts()
    for cat, count in cat_counts.items():
        total = len(df[df["category"] == cat])
        pct = (count / total * 100) if total > 0 else 0.0
        print(f"  {cat:<20}: {count} / {total} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
