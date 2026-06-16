"""Categorizes failures and generates a markdown report.

Reads reports/failure_clusters.csv and outputs reports/failure_analysis_report.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def df_to_markdown_simple(df: pd.DataFrame) -> str:
    """Simple markdown table formatter for pandas DataFrame."""
    if df.empty:
        return ""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    divider = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join([header, divider] + rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters-csv", type=str, default="./reports/failure_clusters.csv")
    parser.add_argument("--benchmark-csv", type=str, default="./reports/solver_benchmark_details.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    args = parser.parse_args()

    clusters_path = Path(args.clusters_csv)
    benchmark_path = Path(args.benchmark_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not clusters_path.exists():
        raise FileNotFoundError(f"Clusters CSV not found at {clusters_path}. Run cluster_failures.py first.")
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found at {benchmark_path}. Run solver_benchmark.py first.")

    print(f"Loading data...")
    df_failed = pd.read_csv(clusters_path)
    df_all = pd.read_csv(benchmark_path)

    total_samples = len(df_all)
    total_failures = len(df_failed)
    solve_rate = (1 - total_failures / total_samples) * 100 if total_samples > 0 else 0.0

    report_lines = []
    report_lines.append("# Solver Failure Analysis Report")
    report_lines.append("")
    report_lines.append(f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"**Overall Pipeline Solve Rate:** {solve_rate:.2f}% ({total_samples - total_failures}/{total_samples} samples)")
    report_lines.append(f"**Total Failures Analyzed:** {total_failures}")
    report_lines.append("")
    
    report_lines.append("## Category Failure Distribution")
    report_lines.append("")
    
    # Category failure table
    cat_stats = []
    for cat in df_all["category"].unique():
        cat_all = df_all[df_all["category"] == cat]
        cat_failed = df_failed[df_failed["category"] == cat]
        
        total = len(cat_all)
        failed = len(cat_failed)
        solved = total - failed
        accuracy = (solved / total * 100) if total > 0 else 0.0
        
        cat_stats.append({
            "Category": cat,
            "Total Samples": total,
            "Solved": solved,
            "Failed": failed,
            "Failure Rate": f"{(failed/total*100) if total > 0 else 0.0:.1f}%",
            "Accuracy": f"{accuracy:.2f}%"
        })
        
    df_cat_stats = pd.DataFrame(cat_stats).sort_values("Failed", ascending=False)
    report_lines.append(df_to_markdown_simple(df_cat_stats))
    report_lines.append("")
    
    report_lines.append("## Top Failure Clusters")
    report_lines.append("")
    
    if df_failed.empty:
        report_lines.append("No failures detected! Excellent pipeline execution.")
    else:
        # Cluster distribution table
        cluster_counts = df_failed["failure_cluster"].value_counts().reset_index()
        cluster_counts.columns = ["Failure Cluster", "Failure Count"]
        cluster_counts["Percentage of Failures"] = cluster_counts["Failure Count"].apply(
            lambda x: f"{(x / total_failures * 100):.1f}%"
        )
        report_lines.append(df_to_markdown_simple(cluster_counts))
        report_lines.append("")
        
        report_lines.append("## Root Cause Analysis & Recommendations")
        report_lines.append("")
        
        # Recommendations by cluster
        recs = {
            "cryptarithm: non-standard input/output length": (
                "**Root Cause:** The input length differs from the assumed standard length of 5. "
                "The examples in train.csv contain escaped backslashes (e.g. `\\'`), changing character counts.\n"
                "**Recommendation:** Update `parsers/prompt_parser.py` and `cryptarithm_solver.py` to tokenize using a "
                "flexible character split instead of strict string index slicing (e.g. splitting on the operator dynamically)."
            ),
            "cryptarithm: complex symbolic mapping (non-concatenation)": (
                "**Root Cause:** Cryptarithm uses symbolic rules other than simple concatenation (e.g. letter-to-digit substitution).\n"
                "**Recommendation:** Implement a backtracking search or constraint satisfaction solver mapping each symbol "
                "to digits 0-9 to handle true cryptarithms."
            ),
            "bit: linear shift stride search failure (fallback used)": (
                "**Root Cause:** The sequence of operators is non-linear or does not match a stride of +1/-1.\n"
                "**Recommendation:** Expand `bit_solver.py` stride search space to include larger strides (e.g. +2, +3) and "
                "non-circular shifts, or support multi-level stride logic."
            ),
            "equation: complex arithmetic/digit mapping (fallback used)": (
                "**Root Cause:** Puzzles rely on complex place-value arithmetic or digit splits that fall outside candidate search.\n"
                "**Recommendation:** Expand candidate arithmetic operations (e.g. prime factorization, bases other than 10, digit sums)."
            ),
            "cipher: incomplete substitution map (vocabulary gap)": (
                "**Root Cause:** The cipher solver's dictionary `wonderland.txt` has missing vocabulary words.\n"
                "**Recommendation:** Supplement `wonderland.txt` with a larger corpus or run character frequency-based "
                "backtracking search when dictionary matches fail."
            ),
            "solver exception / crash": (
                "**Root Cause:** Unexpected edge cases triggering python traceback exceptions.\n"
                "**Recommendation:** Implement safer boundary checks and add robust try-catch blocks."
            )
        }
        
        for cluster in cluster_counts["Failure Cluster"]:
            if cluster in recs:
                report_lines.append(f"### {cluster}")
                report_lines.append(recs[cluster])
                report_lines.append("")

    report_path = out_dir / "failure_analysis_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote analysis report to {report_path}")


if __name__ == "__main__":
    main()
