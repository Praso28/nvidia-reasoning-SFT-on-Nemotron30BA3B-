"""Deep dive analysis of specific failing cryptarithm cases to identify root causes."""
import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import CryptarithmSolver, is_concat

df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')

# Cases to inspect
inspect_ids = ['012cab1f', '01b2aa67', '00c032a8', '022c4d73', '02664ad5', '0454705a']

solver = CryptarithmSolver()

for pid in inspect_ids:
    row = df[df['id'] == pid].iloc[0]
    prompt = row['prompt']
    gt = str(row['answer']).strip()
    parsed = parse_prompt(prompt)
    
    print(f"\n{'='*60}")
    print(f"ID: {pid}  GT: {repr(gt)}")
    print(f"Examples:")
    for ex in parsed['examples']:
        print(f"  {ex['input_value']!r} = {ex['output_value']!r}")
    print(f"Question: {parsed['question']!r}")
    
    # Show what the examples look like as tuples
    examples_parsed = []
    for ex in parsed['examples']:
        inp = str(ex['input_value'])
        out = str(ex['output_value'])
        if len(inp) == 5:
            tup = (inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out))
            examples_parsed.append(tup)
            concat_flag = is_concat(tup)
            print(f"  Parsed: {tup}  is_concat={concat_flag}")
        else:
            print(f"  SKIP (len={len(inp)}): {inp!r}")
    
    res = solver.solve(prompt)
    print(f"Solver answer: {repr(res['answer'])}  confidence: {res['confidence']}")
    if 'error' in res['metadata']:
        print(f"Error: {res['metadata']['error']}")
