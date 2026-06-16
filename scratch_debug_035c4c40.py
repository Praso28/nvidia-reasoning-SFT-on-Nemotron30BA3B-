import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Correct mapping for 035c4c40
mapping = {'#': 1, '>': 3, '<': 7, '/': 5, '(': 9, '`': 2, '?': 6, '-': 0, '|': 8, '%': 4, "'": 0}
correct_ops = {'*': ('multiply+1', True, True), '-': ('absolute difference', True, True)}

def get_candidates(a_val, b_val, rev_ops, rev_res):
    sa = f"{a_val:02d}"
    sb = f"{b_val:02d}"
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta)
    ctb_val = int(ctb)
    out = []
    for name, res in _common_candidates(cta_val, ctb_val, cta, ctb):
        out.append((name, _rev(res) if rev_res else res))
    for name, res in _rare_candidates(cta_val, ctb_val, cta, ctb):
        out.append((name, _rev(res) if rev_res else res))
    return out

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")
row = df[df["id"] == "035c4c40"].iloc[0]
prompt = row["prompt"]
gt_ans = str(row["answer"]).strip()

parsed = parse_prompt(prompt)
examples = parsed["examples"]
question = parsed["question"]

examples_parsed = []
for ex in examples:
    inp = str(ex["input_value"])
    out = str(ex["output_value"])
    examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
    
q = str(question)
query = (q[0], q[1], q[2], q[3], q[4])

print("Tracing equations:")
for eq_idx, (s0, s1, op_sym, s3, s4, rsyms) in enumerate(examples_parsed):
    d0, d1, d3, d4 = mapping[s0], mapping[s1], mapping[s3], mapping[s4]
    a_val = d0 * 10 + d1
    b_val = d3 * 10 + d4
    print(f"\nEq {eq_idx}: {s0}{s1} {op_sym} {s3}{s4} = {''.join(rsyms)}")
    print(f"  Mapped inputs: A={a_val}, B={b_val}")
    
    op_name, rev_ops, rev_res = correct_ops[op_sym]
    print(f"  Checking op rule: {op_name}, rev_ops={rev_ops}, rev_res={rev_res}")
    
    candidates = get_candidates(a_val, b_val, rev_ops, rev_res)
    res_str = None
    for name, r_str in candidates:
        if name == op_name:
            res_str = r_str
            break
            
    print(f"  Candidate result string before zfill: {res_str}")
    if res_str is None:
        print("  FAIL: candidate not found!")
        continue
    
    # Apply zfill to support leading zeros
    if res_str.startswith("-"):
        res_str = "-" + res_str[1:].zfill(len(rsyms) - 1)
    else:
        res_str = res_str.zfill(len(rsyms))
        
    print(f"  Candidate result string after zfill: {res_str}")
    
    if len(res_str) != len(rsyms):
        print(f"  FAIL: length mismatch! len(res_str)={len(res_str)} vs len(rsyms)={len(rsyms)}")
        continue
    if not res_str.isdigit():
        print("  FAIL: res_str not digit!")
        continue
        
    consistent = True
    for i, r in enumerate(rsyms):
        digit = int(res_str[i])
        expected_digit = mapping[r]
        if expected_digit != digit:
            print(f"  FAIL: symbol '{r}' mapped to {expected_digit} but expected {digit} from result")
            consistent = False
            break
    if consistent:
        print("  SUCCESS: consistent!")
