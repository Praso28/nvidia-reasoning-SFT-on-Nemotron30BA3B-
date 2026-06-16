import pandas as pd
from tqdm import tqdm
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver, is_concat

df = pd.read_csv("train.csv")
crypt_indices = [i for i, row in enumerate(df["prompt"]) if parse_prompt(row)["category"] == "cryptarithm"]

print(f"Found {len(crypt_indices)} cryptarithms.")

# Let's check a sample of cryptarithms to see if any are solved only with unique=False
# We can run the first 100 cryptarithms
for idx in crypt_indices[:50]:
    row = df.iloc[idx]
    prompt = row["prompt"]
    parsed = parse_prompt(prompt)
    
    examples = parsed["examples"]
    question = parsed["question"]
    
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        if len(inp) != 5:
            continue
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
        
    q = str(question)
    query = (q[0], q[1], q[2], q[3], q[4])
    arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]
    
    if not arith_examples:
        continue
        
    # Get unique symbols count
    all_syms = set()
    for ex in arith_examples:
        s0, s1, _, s3, s4, rsyms = ex
        all_syms.update([s0, s1, s3, s4])
        all_syms.update(rsyms)
    all_syms.update(query)
    
    if len(all_syms) > 10:
        print(f"Index {idx} has {len(all_syms)} unique symbols (non-unique required?) - GT: {row['answer']}")
