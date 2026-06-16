"""Operator frequency and ceiling estimation for equation research."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from src.parsers.prompt_parser import parse_prompt
from src.equation_research.operator_catalog import get_operator_type
from src.equation_research.ambiguity_detector import detect_equation_ambiguity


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

    # Filter equation rows
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    eq_df = df[df["category"] == "equation"].copy()

    print(f"Found {len(eq_df)} equation samples. Analyzing operators and ambiguity...")

    operator_counter = Counter()
    status_counter = Counter()

    for idx, row in tqdm(eq_df.iterrows(), total=len(eq_df)):
        parsed = parse_prompt(row["prompt"])
        
        # Analyze operator family
        ambiguity_res = detect_equation_ambiguity(parsed["examples"], parsed["question"])
        status = ambiguity_res["status"]
        status_counter[status] += 1
        
        # Check matching rules' operator type
        rules = ambiguity_res["matching_rules"]
        if rules:
            # e.g., 'addition_revOps:False_revRes:False' -> 'addition'
            op_name = rules[0].split("_")[0]
            op_type = get_operator_type(op_name)
            operator_counter[op_type] += 1
        else:
            operator_counter["unknown"] += 1

    # Save reports
    freq_data = []
    for op_type, count in operator_counter.items():
        freq_data.append({
            "operator_type": op_type,
            "count": count,
            "percentage": (count / len(eq_df)) * 100
        })
    freq_df = pd.DataFrame(freq_data)
    freq_df.to_csv(out_dir / "equation_operator_frequency.csv", index=False)
    print("Wrote equation_operator_frequency.csv")

    # Estimate score ceiling and ambiguity rate
    total = len(eq_df)
    det = status_counter["deterministic"]
    amb = status_counter["ambiguous"]
    unsol = status_counter["unsolvable"]
    
    print("\n--- Equation Solvability Summary ---")
    print(f"Total equation prompts: {total}")
    print(f"Deterministic: {det} ({det/total*100:.2f}%)")
    print(f"Ambiguous: {amb} ({amb/total*100:.2f}%)")
    print(f"Unsolvable: {unsol} ({unsol/total*100:.2f}%)")
    print(f"Theoretical Score Ceiling: {(det + amb)/total*100:.2f}%")


if __name__ == "__main__":
    main()
