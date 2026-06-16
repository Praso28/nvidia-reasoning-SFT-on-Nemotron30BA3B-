"""Baseline difficulty metrics for prompts.

Simple heuristics: prompt length, entropy, token rarity, and structural complexity.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def compute_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # normalize metrics
    df["norm_len"] = (df["prompt_len_chars"] - df["prompt_len_chars"].min()) / (
        df["prompt_len_chars"].max() - df["prompt_len_chars"].min() + 1e-9
    )
    df["norm_entropy"] = (df["char_entropy"] - df["char_entropy"].min()) / (
        df["char_entropy"].max() - df["char_entropy"].min() + 1e-9
    )
    df["difficulty_score"] = 0.6 * df["norm_len"] + 0.4 * df["norm_entropy"]
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="./reports")
    args = parser.parse_args()
    rdir = Path(args.reports_dir)
    df = pd.read_csv(rdir / "annotated_samples.csv")
    ent = pd.read_csv(rdir / "prompt_char_entropy.csv")
    df["char_entropy"] = ent["char_entropy"]
    out = compute_difficulty(df)
    out[["id", "difficulty_score"]].to_csv(rdir / "difficulty_metrics.csv", index=False)
    print("Wrote difficulty_metrics.csv")
