import pandas as pd
import json
import random
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver

def main():
    random.seed(42)
    
    # Load data
    train_df = pd.read_csv('../train.csv')
    details_df = pd.read_csv('reports/solver_benchmark_details.csv')
    
    # Merge to get prompt and benchmark results together
    merged_df = pd.merge(train_df, details_df, on='id')
    
    # Filter for correct cryptarithms
    correct_crypt = merged_df[
        (merged_df['category'] == 'cryptarithm') & 
        (merged_df['is_correct'] == True)
    ]
    
    total_solved = len(correct_crypt)
    print(f"Total correct cryptarithm examples found: {total_solved}")
    
    # Sample up to 100 cases
    sample_size = min(100, total_solved)
    sampled = correct_crypt.sample(n=sample_size, random_state=42)
    
    solver = CryptarithmSolver()
    
    output_records = []
    for idx, row in sampled.iterrows():
        pid = row['id']
        prompt = row['prompt']
        gt = str(row['ground_truth']).strip()
        
        # Solve again to capture full metadata and reasoning
        res = solver.solve(prompt)
        pred = res['answer']
        confidence = res['confidence']
        metadata = res['metadata']
        
        # Double check match
        is_match = (pred.lower() == gt.lower())
        
        # Extract rule / reasoning
        reasoning = ""
        if 'rule' in metadata:
            reasoning = f"Rule-based Fast Path: {metadata['rule']} on operator '{metadata.get('op')}'"
        elif 'mapping' in metadata:
            mapping_str = ", ".join(f"'{k}':{v}" for k, v in sorted(metadata['mapping'].items()))
            ops_str = ", ".join(f"'{k}':{v}" for k, v in sorted(metadata['ops'].items()))
            reasoning = f"Backtracking search found unique mapping: {{{mapping_str}}} and operators: {{{ops_str}}}"
        elif 'non_unique' in metadata:
            mapping_str = ", ".join(f"'{k}':{v}" for k, v in sorted(metadata['mapping'].items()))
            ops_str = ", ".join(f"'{k}':{v}" for k, v in sorted(metadata['ops'].items()))
            reasoning = f"Backtracking search (non-unique fallback) found mapping: {{{mapping_str}}} and operators: {{{ops_str}}}"
        else:
            reasoning = f"Error or unknown solver path: {metadata.get('error')}"
            
        record = {
            "id": pid,
            "prompt": prompt,
            "expected_answer": gt,
            "predicted_answer": pred,
            "is_correct": is_match,
            "confidence": confidence,
            "solver_reasoning": reasoning
        }
        output_records.append(record)
        
    # Write to a JSON file for the report generation
    out_path = Path('reports/cryptarithm_verification_data.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_records, f, indent=2)
        
    print(f"Successfully wrote {len(output_records)} verification records to {out_path}")

if __name__ == '__main__':
    main()
