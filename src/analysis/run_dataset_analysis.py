"""Runner script to execute dataset analysis end-to-end."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis.dataset_report import analyze
from src.analysis.category_statistics import category_stats
from src.analysis.difficulty_analysis import compute_difficulty
from src.analysis.ambiguity_detector import detect_ambiguity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="../train.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"data file not found: {data_path}")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1) Run base dataset analysis
    print("Running dataset intelligence report...")
    analyze(df, out_dir)
    
    # Reload annotated samples for subsequent scripts
    annotated_df = pd.read_csv(out_dir / "annotated_samples.csv")
    
    # 2) Run category statistics
    print("Running category statistics...")
    stats = category_stats(annotated_df)
    stats.to_csv(out_dir / "category_stats.csv", index=False)
    print("Wrote category_stats.csv")
    
    # 3) Run difficulty analysis
    print("Running difficulty analysis...")
    ent = pd.read_csv(out_dir / "prompt_char_entropy.csv")
    annotated_df["char_entropy"] = ent["char_entropy"]
    diff_df = compute_difficulty(annotated_df)
    diff_df[["id", "difficulty_score"]].to_csv(out_dir / "difficulty_metrics.csv", index=False)
    print("Wrote difficulty_metrics.csv")
    
    # 4) Run ambiguity detector
    print("Running ambiguity detection...")
    amb_df = detect_ambiguity(annotated_df)
    amb_df[["id", "ambiguous_score"]].to_csv(out_dir / "ambiguity_report.csv", index=False)
    print("Wrote ambiguity_report.csv")
    
    print("Dataset analysis run completed successfully!")


if __name__ == "__main__":
    main()
