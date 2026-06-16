import pandas as pd
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.training.prepare_dataset_v2 import (
    TRACE_GENERATORS,
    generate_trace_safe,
    extract_boxed_answer,
    compare_answers
)

def main():
    # Load all data
    train_df = pd.read_csv('../train.csv')
    train_df["category"] = train_df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    
    details_df = pd.read_csv('reports/solver_benchmark_details.csv')
    
    # Correct cases from details
    correct_details = details_df[details_df['is_correct'] == True]
    correct_ids = set(correct_details['id'])
    
    # Load SFT dataset
    sft_ids = set()
    sft_by_cat = {}
    sft_path = Path('training/sft_dataset_v2.jsonl')
    with open(sft_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                # SFT ID format is real_<row_id>
                pid = entry['id'].replace('real_', '')
                sft_ids.add(pid)
                cat = entry['category']
                sft_by_cat[cat] = sft_by_cat.get(cat, 0) + 1
                
    # Basic counts
    print(f"Benchmark correct cases: {len(correct_ids)}")
    print(f"SFT dataset cases: {len(sft_ids)}")
    print(f"Overall Discrepancy: {len(correct_ids) - len(sft_ids)}")
    
    # Identify the correct cases that are missing from SFT
    missing_ids = correct_ids - sft_ids
    print(f"Number of correct cases missing in SFT: {len(missing_ids)}")
    
    # Category stats
    stats = []
    skipped_reasons = {}
    
    # Group train_df by category and details
    for cat in train_df['category'].unique():
        cat_train = train_df[train_df['category'] == cat]
        cat_correct_details = correct_details[correct_details['category'] == cat]
        
        bench_correct_count = len(cat_correct_details)
        sft_added_count = sft_by_cat.get(cat, 0)
        diff = bench_correct_count - sft_added_count
        
        stats.append({
            "Category": cat,
            "Benchmark Solved": bench_correct_count,
            "SFT Added": sft_added_count,
            "Discrepancy": diff
        })
        
        # Analyze why missing
        cat_missing = cat_correct_details[cat_correct_details['id'].isin(missing_ids)]
        for _, row in cat_missing.iterrows():
            pid = row['id']
            prompt_row = train_df[train_df['id'] == pid].iloc[0]
            prompt = prompt_row['prompt']
            gt_ans = str(prompt_row['answer']).strip()
            
            # Re-run preparation logic to find why it was skipped
            trace = generate_trace_safe(cat, prompt)
            if trace is None:
                reason = "Trace generation failed (returned None / exception)"
            else:
                trace_ans = extract_boxed_answer(trace)
                if trace_ans is None:
                    reason = "Failed to extract boxed answer from trace"
                elif not compare_answers(gt_ans, trace_ans):
                    reason = f"Trace answer mismatch (GT: '{gt_ans}', Trace: '{trace_ans}')"
                else:
                    reason = "Unknown (passed checks in rerun?)"
            
            skipped_reasons.setdefault(cat, {}).setdefault(reason, []).append(pid)
            
    stats_df = pd.DataFrame(stats)
    print("\n--- Category Breakdown ---")
    print(stats_df.to_string(index=False))
    
    # Save the detailed summary of skipped reasons
    print("\n--- Detailed Skip Reasons for Missing Examples ---")
    skipped_summary = {}
    for cat, reasons in skipped_reasons.items():
        print(f"\nCategory: {cat}")
        skipped_summary[cat] = {}
        for reason, ids in reasons.items():
            print(f"  - {reason}: {len(ids)} cases")
            skipped_summary[cat][reason] = {
                "count": len(ids),
                "sample_ids": ids[:5]
            }
            
    with open('reports/coverage_accounting_details.json', 'w', encoding='utf-8') as f:
        json.dump({
            "summary_table": stats,
            "skipped_reasons": skipped_summary
        }, f, indent=2)
        
    print(f"\nWrote full report to reports/coverage_accounting_details.json")

if __name__ == '__main__':
    main()
