import sys
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

from src.traces.crypt_trace_v2 import generate_crypt_trace

def main():
    df = pd.read_csv("train.csv")
    row = df[df["id"] == "00457d26"].iloc[0]
    prompt = row["prompt"]
    gt = "@&"
    
    print("Generating backtracking trace for ID 00457d26...")
    trace = generate_crypt_trace(prompt, gt_ans=gt)
    print("\n=== GENERATED TRACE ===")
    print(trace)

if __name__ == '__main__':
    main()
