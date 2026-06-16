"""Operator statistics for bit manipulation research."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from src.parsers.prompt_parser import parse_prompt
from src.bit_research.rule_miner import RuleMiner
from src.bit_research.operator_detector import detect_operator_family
from src.bit_research.complexity_estimator import estimate_rule_complexity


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

    # Filter bit manipulation rows
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    bit_df = df[df["category"] == "bit_manipulation"].copy()

    print(f"Mined {len(bit_df)} bit manipulation samples. Analyzing...")

    miner = RuleMiner()
    
    operator_counter = Counter()
    complexity_records = []

    for idx, row in tqdm(bit_df.iterrows(), total=len(bit_df)):
        rules = miner.mine_rules(row["prompt"])
        
        # Count operator families
        for r in rules:
            fam = detect_operator_family(r)
            operator_counter[fam] += 1
            
        # Estimate complexity
        metrics = estimate_rule_complexity(rules)
        metrics["id"] = row["id"]
        complexity_records.append(metrics)

    # Save operator frequencies
    freq_df = pd.DataFrame(operator_counter.most_common(), columns=["operator_family", "count"])
    freq_df["percentage"] = (freq_df["count"] / freq_df["count"].sum()) * 100
    freq_df.to_csv(out_dir / "bit_operator_frequency.csv", index=False)
    print("Wrote bit_operator_frequency.csv")

    # Save complexity report
    comp_df = pd.DataFrame(complexity_records)
    comp_df = comp_df[["id", "complexity_score", "operator_depth", "num_pair_operators", "determinism"]]
    comp_df.to_csv(out_dir / "bit_complexity_report.csv", index=False)
    print("Wrote bit_complexity_report.csv")


if __name__ == "__main__":
    main()
