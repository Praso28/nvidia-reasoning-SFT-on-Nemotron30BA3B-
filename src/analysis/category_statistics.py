"""Utilities for computing category-level statistics and distributions."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def category_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    stats = (
        df.groupby("category_guess")
        .agg(total_samples=("id", "count"), mean_prompt_len=("prompt_len_chars", "mean"))
        .reset_index()
    )
    return stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="./reports")
    args = parser.parse_args()
    rdir = Path(args.reports_dir)
    df = pd.read_csv(rdir / "annotated_samples.csv")
    stats = category_stats(df)
    stats.to_csv(rdir / "category_stats.csv", index=False)
    print("Wrote category_stats.csv")
