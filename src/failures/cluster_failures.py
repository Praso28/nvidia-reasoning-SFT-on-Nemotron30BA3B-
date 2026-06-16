"""Clusters solver failures.

Reads reports/failed_cases.csv and groups failures into logical error clusters
based on heuristics (e.g., parsing errors, dictionary gaps, search failures).
Outputs reports/failure_clusters.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def determine_cluster(row: pd.Series) -> str:
    category = str(row["category"])
    pred = str(row["prediction"])
    gt = str(row["ground_truth"])
    error = str(row["error"]) if pd.notna(row["error"]) else ""

    if error and ("exception" in error.lower() or "error" in error.lower() or "raise" in error.lower()):
        return "solver exception / crash"

    if category == "cryptarithm":
        if "length" in error.lower() or len(gt) != 4:
            return "cryptarithm: non-standard input/output length"
        return "cryptarithm: complex symbolic mapping (non-concatenation)"

    if category == "bit_manipulation":
        if pred == "11111111" or not pred:
            return "bit: linear shift stride search failure (fallback used)"
        return "bit: partial column extrapolation mismatch"

    if category == "equation":
        if "parse" in error.lower():
            return "equation: expression parse failure"
        return "equation: complex arithmetic/digit mapping (fallback used)"

    if category == "cipher":
        if "?" in pred or not pred:
            return "cipher: incomplete substitution map (vocabulary gap)"
        return "cipher: phrase decoding mismatch"

    if category == "unit_conversion" or category == "gravity":
        try:
            # Check if it was close but mismatched due to precision
            f_gt = float(gt)
            f_pred = float(pred)
            if abs(f_gt - f_pred) < 1.0:
                return "numeric: precision / floating-point rounding error"
        except ValueError:
            pass
        return "numeric: incorrect factor fitting"

    if category == "numeral":
        return "numeral: format/conversion mismatch"

    return "general: unclassified value discrepancy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failed-cases", type=str, default="./reports/failed_cases.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    args = parser.parse_args()

    failed_path = Path(args.failed_cases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not failed_path.exists():
        raise FileNotFoundError(
            f"Failed cases not found at {failed_path}. Run collect_failures.py first."
        )

    print(f"Loading failed cases from {failed_path}...")
    df = pd.read_csv(failed_path)

    if df.empty:
        print("No failed cases to cluster.")
        # Create empty output
        df["failure_cluster"] = []
        df.to_csv(out_dir / "failure_clusters.csv", index=False)
        return

    # Assign clusters
    print("Clustering failures...")
    df["failure_cluster"] = df.apply(determine_cluster, axis=1)

    # Save output
    out_path = out_dir / "failure_clusters.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote failure clusters to {out_path}")

    # Print summary
    print("\nFailure Clusters Summary:")
    cluster_counts = df["failure_cluster"].value_counts()
    for cluster, count in cluster_counts.items():
        print(f"  {cluster:<55}: {count}")


if __name__ == "__main__":
    main()
