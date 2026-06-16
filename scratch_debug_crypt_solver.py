import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

def main():
    df = pd.read_csv("train.csv")
    df["category"] = df["prompt"].apply(lambda p: parse_prompt(p)["category"])
    crypt_df = df[df["category"] == "cryptarithm"]
    print(f"Total cryptarithm examples: {len(crypt_df)}")
    
    count = 0
    for idx, row in crypt_df.iterrows():
        pid = row["id"]
        prompt = row["prompt"]
        gt = str(row["answer"]).strip()
        
        trace = generate_crypt_trace(prompt, gt_ans=gt)
        if trace is None:
            count += 1
            if count <= 5:
                print(f"\nFailed to generate trace for ID: {pid}")
                print(f"Prompt:\n{prompt}")
                print(f"GT: {gt}")
            
    print(f"\nTotal failures out of {len(crypt_df)}: {count} ({count/len(crypt_df)*100:.1f}%)")

if __name__ == "__main__":
    main()
