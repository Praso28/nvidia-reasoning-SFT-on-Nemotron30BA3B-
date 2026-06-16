"""Dataset intelligence utilities.

Produces CSV reports describing the dataset and basic heuristics for category detection.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def simple_tokenize(text: str) -> List[str]:
    return text.split()


def entropy(freqs: Dict[str, int]) -> float:
    total = sum(freqs.values())
    if total == 0:
        return 0.0
    ent = 0.0
    for v in freqs.values():
        p = v / total
        ent -= p * math.log2(p)
    return ent


def detect_category_keywords(prompt: str) -> str:
    p = prompt.lower()
    if "8-bit" in p or "binary" in p or "bit" in p and "->" in p:
        return "bit_manipulation"
    if "numeral" in p or "roman" in p or "write the number" in p:
        return "numeral"
    if "convert" in p or "m becomes" in p or "measurement" in p:
        return "unit_conversion"
    if "g*t^2" in p or "falling" in p or "distance" in p and "t" in p:
        return "gravity"
    if "decrypt" in p or "encryption" in p or "decrypt the following" in p:
        return "cipher"
    if "/" in p or "|" in p or "=" in p and "determine" in p:
        return "equation"
    return "unknown"


def analyze(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["prompt_len_chars"] = df["prompt"].str.len()
    df["answer_len_chars"] = df["answer"].str.len()

    df["prompt_tokens"] = df["prompt"].fillna("").apply(simple_tokenize)
    df["answer_tokens"] = df["answer"].fillna("").apply(simple_tokenize)
    df["prompt_len_tokens"] = df["prompt_tokens"].apply(len)
    df["answer_len_tokens"] = df["answer_tokens"].apply(len)

    # character sets
    df["prompt_chars"] = df["prompt"].apply(lambda s: list(s))

    # category heuristic
    df["category_guess"] = df["prompt"].apply(detect_category_keywords)

    # summary
    total = len(df)
    summary_data = {
        "metric": [
            "total_samples",
            "mean_prompt_chars",
            "median_prompt_chars",
            "mean_answer_chars",
            "median_answer_chars"
        ],
        "value": [
            total,
            float(df["prompt_len_chars"].mean()),
            float(df["prompt_len_chars"].median()),
            float(df["answer_len_chars"].mean()),
            float(df["answer_len_chars"].median())
        ]
    }
    pd.DataFrame(summary_data).to_csv(out_dir / "dataset_summary.csv", index=False)

    # category distribution (counts & percentages)
    counts = df["category_guess"].value_counts()
    percentages = df["category_guess"].value_counts(normalize=True) * 100
    cat_dist = pd.DataFrame({
        "category": counts.index,
        "count": counts.values,
        "percentage": percentages.values
    })
    cat_dist.to_csv(out_dir / "category_distribution.csv", index=False)

    # prompt length distribution
    df["prompt_len_chars"].to_csv(out_dir / "prompt_lengths.csv", index=False, header=["prompt_len_chars"])
    df["answer_len_chars"].to_csv(out_dir / "answer_lengths.csv", index=False, header=["answer_len_chars"])

    # token statistics: top tokens
    token_counter = Counter()
    for tokens in df["prompt_tokens"]:
        token_counter.update(tokens)
    top_tokens = token_counter.most_common(200)
    pd.DataFrame(top_tokens, columns=["token", "count"]).to_csv(out_dir / "prompt_top_tokens.csv", index=False)

    # entropy per prompt (characters)
    entropies = df["prompt"].fillna("").apply(lambda s: entropy(Counter(s)))
    entropies.to_csv(out_dir / "prompt_char_entropy.csv", index=False, header=["char_entropy"])

    # unique symbol counts
    df["unique_chars_count"] = df["prompt"].fillna("").apply(lambda s: len(set(s)))
    df["unique_chars_count"].to_csv(out_dir / "prompt_unique_symbol_counts.csv", index=False, header=["unique_chars_count"])

    # save annotated sample with category guess
    df[["id", "category_guess", "prompt_len_chars", "prompt_len_tokens", "answer_len_chars"]].to_csv(out_dir / "annotated_samples.csv", index=False)

    print(f"Wrote reports to {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="./train.csv", help="Path to train.csv")
    parser.add_argument("--out-dir", type=str, default="./reports", help="Output directory for reports")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"data file not found: {data_path}")

    df = pd.read_csv(data_path)
    analyze(df, Path(args.out_dir))


if __name__ == "__main__":
    main()
