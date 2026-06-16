"""Solver benchmark script.

Runs all programmatic solvers on train.csv and computes category-wise and overall accuracy.
Outputs reports/coverage_report.csv.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from tqdm import tqdm

import pandas as pd

from src.parsers.prompt_parser import parse_prompt

def compare_answers(ground_truth: str, predicted: str) -> bool:
    """Compare answers with tolerance for floats and strict check for binary strings."""
    gt = str(ground_truth).strip()
    pred = str(predicted).strip()

    if not gt or not pred:
        return False

    if re.fullmatch(r"[01]+", gt):
        return pred.lower() == gt.lower()

    try:
        gt_val = float(gt)
        pred_val = float(pred)
        return math.isclose(gt_val, pred_val, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return pred.lower() == gt.lower()


def evaluate_row(args_tuple):
    row_id, prompt, gt_ans, cat = args_tuple
    
    from src.solvers.numeral_solver import NumeralSolver
    from src.solvers.gravity_solver import GravitySolver
    from src.solvers.unit_solver import UnitSolver
    from src.solvers.cipher_solver import CipherSolver
    from src.solvers.equation_solver import EquationSolver
    from src.solvers.bit_solver import BitSolver
    from src.solvers.cryptarithm_solver import CryptarithmSolver
    
    solvers = {
        "numeral": NumeralSolver(),
        "gravity": GravitySolver(),
        "unit_conversion": UnitSolver(),
        "cipher": CipherSolver(),
        "equation": EquationSolver(),
        "bit_manipulation": BitSolver(),
        "cryptarithm": CryptarithmSolver(),
    }
    
    pred_ans = ""
    confidence = 0.0
    error_msg = ""
    
    if cat in solvers:
        try:
            res = solvers[cat].solve(prompt)
            pred_ans = res["answer"]
            confidence = res["confidence"]
            if not pred_ans and "error" in res["metadata"]:
                error_msg = res["metadata"]["error"]
        except Exception as e:
            error_msg = str(e)
    else:
        error_msg = f"Unknown category: {cat}"
        
    is_correct = compare_answers(gt_ans, pred_ans)
    
    return {
        "id": row_id,
        "category": cat,
        "ground_truth": gt_ans,
        "prediction": pred_ans,
        "is_correct": is_correct,
        "confidence": confidence,
        "error": error_msg
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="../train.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    parser.add_argument("--category", type=str, default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"data file not found: {data_path}")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Filter rows first
    rows_to_evaluate = []
    for idx, row in df.iterrows():
        prompt = row["prompt"]
        parsed = parse_prompt(prompt)
        cat = parsed["category"]
        if args.category and cat != args.category:
            continue
        rows_to_evaluate.append((row["id"], prompt, row["answer"], cat))

    print(f"Evaluating {len(rows_to_evaluate)} rows...")

    from concurrent.futures import ProcessPoolExecutor
    import os

    num_workers = args.workers
    results = []

    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            for res in tqdm(executor.map(evaluate_row, rows_to_evaluate), total=len(rows_to_evaluate)):
                results.append(res)
    else:
        for item in tqdm(rows_to_evaluate):
            results.append(evaluate_row(item))

    results_df = pd.DataFrame(results)

    # Category stats
    stats = []
    print("\n--- Solver Coverage Report ---")
    print(f"{'Category':<20} | {'Total':<6} | {'Solved':<6} | {'Accuracy':<8}")
    print("-" * 50)

    for cat in sorted(df["prompt"].apply(lambda p: parse_prompt(p)["category"]).unique()):
        cat_df = results_df[results_df["category"] == cat] if len(results_df) > 0 else pd.DataFrame()
        total = len(cat_df)
        solved = cat_df["is_correct"].sum() if total > 0 else 0
        accuracy = (solved / total * 100) if total > 0 else 0.0
        print(f"{cat:<20} | {total:<6} | {solved:<6} | {accuracy:.2f}%")
        stats.append({
            "Category": cat,
            "Total": total,
            "Solved": solved,
            "Accuracy": f"{accuracy:.2f}%"
        })

    # Overall stats
    total = len(results_df)
    solved = results_df["is_correct"].sum() if total > 0 else 0
    accuracy = (solved / total * 100) if total > 0 else 0.0
    print("-" * 50)
    print(f"{'TOTAL':<20} | {total:<6} | {solved:<6} | {accuracy:.2f}%")
    stats.append({
        "Category": "TOTAL",
        "Total": total,
        "Solved": solved,
        "Accuracy": f"{accuracy:.2f}%"
    })

    # Save reports
    pd.DataFrame(stats).to_csv(out_dir / "coverage_report.csv", index=False)
    results_df.to_csv(out_dir / "solver_benchmark_details.csv", index=False)
    print(f"\nWrote reports to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
