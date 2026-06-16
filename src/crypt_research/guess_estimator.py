"""Guess estimator for cryptarithm research.

Runs over train.csv and saves reports/cryptarithm_report.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from src.parsers.prompt_parser import parse_prompt
from src.crypt_research.ambiguity_analyzer import analyze_cryptarithm_ambiguity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="../train.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"data file not found: {data_path}")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Filter cryptarithm rows
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_df = df[df["category"] == "cryptarithm"].copy()

    print(f"Found {len(crypt_df)} cryptarithm samples. Analyzing ambiguity...")

    records = []
    for idx, row in tqdm(crypt_df.iterrows(), total=len(crypt_df)):
        parsed = parse_prompt(row["prompt"])
        classification = analyze_cryptarithm_ambiguity(parsed["examples"], parsed["question"])
        records.append({
            "id": row["id"],
            "classification": classification
        })

    report_df = pd.DataFrame(records)
    report_df.to_csv(out_dir / "cryptarithm_report.csv", index=False)
    print("Wrote cryptarithm_report.csv")
    print(report_df["classification"].value_counts())


if __name__ == "__main__":
    main()
