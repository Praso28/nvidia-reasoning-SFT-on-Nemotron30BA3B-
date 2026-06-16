import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.traces.crypt_trace_v2 import generate_crypt_trace

def main():
    # Load some verification data
    with open('reports/cryptarithm_verification_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    backtracking_cases = [c for c in data if "Backtracking" in c["solver_reasoning"]]
    print(f"Found {len(backtracking_cases)} backtracking cases.")
    
    # Test on the first 2 cases
    for i, case in enumerate(backtracking_cases[:2]):
        print(f"\n--- TESTING CASE {i+1} (ID: {case['id']}) ---")
        prompt = case["prompt"]
        print("Prompt:")
        print(prompt)
        print("\nGround Truth Answer:", case["expected_answer"])
        
        trace = generate_crypt_trace(prompt)
        print("\nGenerated Trace:")
        print(trace)
        print("-" * 80)

if __name__ == '__main__':
    main()
