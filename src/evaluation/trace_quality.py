"""Trace quality analyzer.

Evaluates generated CoT reasoning traces on train.csv for supported categories.
Measures length, branching factor, lexical complexity, and flags risky traces.
Outputs reports/trace_quality_report.md and reports/trace_quality_metrics.csv.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from tqdm import tqdm

from src.parsers.prompt_parser import parse_prompt
from src.traces.numeral_trace import generate_numeral_trace
from src.traces.bit_trace import generate_bit_trace
from src.traces.equation_trace import generate_equation_trace
from src.traces.crypt_trace import generate_crypt_trace


def extract_boxed_answer(trace: str) -> Optional[str]:
    """Extract the value inside the final \\boxed{...} of the trace."""
    # Match last occurrence of \boxed{...}
    matches = re.findall(r"\\boxed\{([^{}]+)\}", trace)
    if matches:
        return matches[-1].strip()
    return None


def calculate_branching_factor(category: str, trace: str) -> float:
    """Estimate branching factor or decision density based on trace category heuristics.
    
    Heuristics:
    - numeral: count of subtraction steps (lines starting with '  [0-9]')
    - bit_manipulation: count of rule matches, trials ('Trying', 'Best:', 'Matching')
    - equation: count of candidates explored ('Trying common/rare operations', 'f(a,b) =')
    - cryptarithm: count of candidate evaluations/loops
    """
    if category == "numeral":
        # Subtraction remainder checks
        return float(len(re.findall(r"\b\d+\s*>=\s*\d+", trace)))
    elif category == "bit_manipulation":
        # Search steps, candidate matches, circular diff groups
        trials = len(re.findall(r"\bTrying\b", trace))
        matches = len(re.findall(r"\bmatch\b", trace))
        return float(trials + matches)
    elif category == "equation":
        # Operands trial iterations
        return float(len(re.findall(r"\bTrying\b|\bf\(", trace)))
    elif category == "cryptarithm":
        # Forward/reverse trials
        return float(len(re.findall(r"\bConcat\b|\bInput:\b", trace)))
    return 0.0


def calculate_symbol_density(trace: str) -> float:
    """Calculate ratio of special math/logical symbols to total characters."""
    symbols = re.findall(r"[>=+\-*/&|^~!@#$%?={}\[\]<>:]", trace)
    if not trace:
        return 0.0
    return len(symbols) / len(trace)


def analyze_trace(category: str, prompt: str, expected_answer: str) -> Dict[str, Any]:
    """Generate and analyze a single trace."""
    trace = None
    error_msg = ""
    
    try:
        if category == "numeral":
            trace = generate_numeral_trace(prompt)
        elif category == "bit_manipulation":
            trace = generate_bit_trace(prompt)
        elif category == "equation":
            trace = generate_equation_trace(prompt)
        elif category == "cryptarithm":
            trace = generate_crypt_trace(prompt)
    except Exception as e:
        error_msg = f"Exception: {str(e)}"

    if not trace:
        return {
            "status": "failed",
            "length_chars": 0,
            "length_words": 0,
            "branching_factor": 0,
            "lexical_diversity": 0.0,
            "symbol_density": 0.0,
            "boxed_answer": "",
            "is_correct": False,
            "is_risky": True,
            "risk_reasons": ["Trace generation failed / returned None", error_msg] if error_msg else ["Trace generation failed / returned None"]
        }

    # Extract answer and verify correctness
    boxed_ans = extract_boxed_answer(trace)
    
    # Comparison logic
    is_correct = False
    if boxed_ans is not None:
        gt = str(expected_answer).strip().lower()
        ba = boxed_ans.strip().lower()
        if re.fullmatch(r"[01]+", gt):
            is_correct = (ba == gt)
        else:
            try:
                # Float comparison tolerance
                gt_val = float(gt)
                ba_val = float(ba)
                is_correct = abs(gt_val - ba_val) < 1e-2 or (gt_val != 0 and abs(gt_val - ba_val) / abs(gt_val) < 1e-2)
            except ValueError:
                is_correct = (ba == gt)

    # Word/Token/Lexical stats
    words = trace.split()
    length_chars = len(trace)
    length_words = len(words)
    unique_words = len(set(words))
    lexical_diversity = unique_words / length_words if length_words > 0 else 0.0
    symbol_density = calculate_symbol_density(trace)
    branching = calculate_branching_factor(category, trace)

    # Risk analysis
    risks = []
    if boxed_ans is None:
        risks.append("No boxed answer found")
    elif not is_correct:
        risks.append(f"Answer mismatch (expected: {expected_answer}, boxed: {boxed_ans})")
    
    # Heuristics for unresolved steps or errors inside trace
    if "?" in trace:
        # Check if the final answer contains ? or if there are unresolved symbols
        risks.append("Contains unresolved question mark ('?')")
    if "pending" in trace.lower():
        risks.append("Contains unresolved 'pending' step")
    if "error" in trace.lower():
        risks.append("Contains 'error' keyword")
    if length_chars > 25000:
        risks.append("Trace is excessively long (>25k chars)")
    if length_chars < 50:
        risks.append("Trace is excessively short (<50 chars)")

    return {
        "status": "success",
        "length_chars": length_chars,
        "length_words": length_words,
        "branching_factor": branching,
        "lexical_diversity": round(lexical_diversity, 4),
        "symbol_density": round(symbol_density, 4),
        "boxed_answer": boxed_ans or "",
        "is_correct": is_correct,
        "is_risky": len(risks) > 0,
        "risk_reasons": risks
    }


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
    parser.add_argument("--data-path", type=str, default="../train.csv")
    parser.add_argument("--out-dir", type=str, default="./reports")
    parser.add_argument("--limit-per-cat", type=int, default=50, help="Max samples per category to analyze to speed up.")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Analyze samples
    supported_cats = ["numeral", "bit_manipulation", "equation", "cryptarithm"]
    
    results = []
    
    # Group by detected category
    print("Categorizing prompts...")
    df["detected_category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    
    for cat in supported_cats:
        cat_df = df[df["detected_category"] == cat]
        if cat_df.empty:
            print(f"No samples found for category: {cat}")
            continue
            
        # Sample if limit is specified
        if args.limit_per_cat > 0 and len(cat_df) > args.limit_per_cat:
            cat_df = cat_df.sample(n=args.limit_per_cat, random_state=42)
            
        print(f"Analyzing {len(cat_df)} traces for category '{cat}'...")
        for _, row in tqdm(cat_df.iterrows(), total=len(cat_df)):
            prompt = row["prompt"]
            ans = row["answer"]
            row_id = row["id"]
            
            analysis = analyze_trace(cat, prompt, ans)
            analysis["id"] = row_id
            analysis["category"] = cat
            analysis["ground_truth"] = ans
            results.append(analysis)

    if not results:
        print("No traces analyzed.")
        return

    results_df = pd.DataFrame(results)
    
    # Save CSV
    csv_path = out_dir / "trace_quality_metrics.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"Wrote detailed metrics to {csv_path}")

    # Generate Markdown Report
    report_lines = []
    report_lines.append("# CoT Trace Quality Analysis Report")
    report_lines.append("")
    report_lines.append(f"**Date:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"**Dataset analyzed:** {data_path.name}")
    report_lines.append(f"**Samples analyzed:** {len(results_df)} total")
    report_lines.append("")
    report_lines.append("## Summary Statistics by Category")
    report_lines.append("")
    
    # Category summary table
    summary_data = []
    for cat in supported_cats:
        cat_results = results_df[results_df["category"] == cat]
        if cat_results.empty:
            continue
            
        total = len(cat_results)
        successes = cat_results[cat_results["status"] == "success"]
        correct = cat_results["is_correct"].sum()
        accuracy = (correct / total * 100) if total > 0 else 0.0
        
        avg_chars = successes["length_chars"].mean() if not successes.empty else 0
        avg_words = successes["length_words"].mean() if not successes.empty else 0
        avg_branching = successes["branching_factor"].mean() if not successes.empty else 0
        avg_lexical = successes["lexical_diversity"].mean() if not successes.empty else 0
        avg_symbols = successes["symbol_density"].mean() if not successes.empty else 0
        
        risky_count = cat_results["is_risky"].sum()
        risky_pct = (risky_count / total * 100) if total > 0 else 0.0
        
        summary_data.append({
            "Category": cat,
            "Total": total,
            "Accuracy": f"{accuracy:.1f}%",
            "Avg Chars": f"{avg_chars:.1f}",
            "Avg Words": f"{avg_words:.1f}",
            "Avg Branching": f"{avg_branching:.1f}",
            "Avg Lexical Div": f"{avg_lexical:.3f}",
            "Avg Symbol Density": f"{avg_symbols:.3f}",
            "Risky Traces": f"{risky_count} ({risky_pct:.1f}%)"
        })

    sum_df = pd.DataFrame(summary_data)
    report_lines.append(df_to_markdown_simple(sum_df))
    report_lines.append("")
    
    # Risky traces highlights
    risky_df = results_df[results_df["is_risky"] == True]
    report_lines.append("## Risky/Failed Traces Highlight")
    report_lines.append("")
    if risky_df.empty:
        report_lines.append("No risky traces detected! All traces passed safety checks.")
    else:
        report_lines.append(f"Detected **{len(risky_df)}** risky/failed traces:")
        report_lines.append("")
        
        risky_sample = risky_df.head(20) # Show first 20 risky traces
        display_cols = ["id", "category", "ground_truth", "boxed_answer", "risk_reasons"]
        
        # Format risk reasons list as a string for the markdown table
        table_df = risky_sample[display_cols].copy()
        table_df["risk_reasons"] = table_df["risk_reasons"].apply(lambda r: ", ".join(r))
        report_lines.append(df_to_markdown_simple(table_df))
        
        if len(risky_df) > 20:
            report_lines.append(f"\n*...and {len(risky_df) - 20} more risky traces in trace_quality_metrics.csv*")
            
    report_path = out_dir / "trace_quality_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote summary report to {report_path}")


if __name__ == "__main__":
    main()
