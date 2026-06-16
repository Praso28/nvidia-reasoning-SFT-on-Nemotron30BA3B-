"""Investigate 022c4d73 - solver fails but should find a mapping.
The examples are:
  // ? |[  -> ?:/   (3-char output from 2+2 inputs)
  )\ ? `|  -> ?':   
  [) $ |:  -> !:'   
  :) $ !:  -> )!'  
Question: :!?'/  -> !'

Key insight: the OUTPUTS have 3 characters for 2-char inputs on each side.
This means the operation must produce 3-digit results.

Let's explore what the correct mapping might be by trying all candidates.
"""
import pandas as pd
from src.parsers.prompt_parser import parse_prompt
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

df = pd.read_csv('f:/D_backup/Work/Nemotron/train.csv')
row = df[df['id'] == '022c4d73'].iloc[0]
prompt = row['prompt']
gt = str(row['answer']).strip()
parsed = parse_prompt(prompt)

print("Examples:")
for ex in parsed['examples']:
    print(f"  {ex['input_value']!r} = {ex['output_value']!r}")
print(f"Question: {parsed['question']!r}")
print(f"GT: {repr(gt)}")

# The examples have 3-character outputs, which means the numeric result 
# after operator application must be a 3-digit number.
# Let's brute-force try all digit assignments for the first example:
# // ? |[  -> ?:/
# s0='/', s1='/', op='?', s3='|', s4='[', rsyms=('?',':','/')
# So: s0=s3, s1=rsyms[0], etc.
# 
# One key observation: s0='/' appears both in left side (pos 0 and 1 = '//')
# AND in the output (rsyms[2]='/')
# So the digit for '/' must map to something consistent.

# Let's look at which symbols appear in each example
examples = parsed['examples']
all_syms = set()
for ex in examples:
    inp = str(ex['input_value'])
    out = str(ex['output_value'])
    for c in inp[:2] + inp[3:] + out:
        all_syms.add(c)
q = str(parsed['question'])
for c in q[:2] + q[3:]:
    all_syms.add(c)

print(f"\nAll unique symbols: {sorted(all_syms)}")
print(f"Count: {len(all_syms)}")

# The real issue: with output length 3, not 2, the solver's backtracking
# may need different reversal configs to match 3-char outputs.
# Let's try all reversal combos manually for the first example:
# Input a='//' (both same), op='?', b='|['
# Symbols: '/', '|', '[', '?', ':'

reversal_combos = [(True, True), (False, False), (True, False), (False, True)]
print("\n--- Brute force candidate search for example 1 ---")
# // ? |[  -> ?:/
# Let's try digit pairs for (//, |[) under each reversal
for d_slash in range(10):
    for d_pipe in range(10):
        for d_bracket in range(10):
            for d_question in range(10):
                for d_colon in range(10):
                    # All 5 unique symbols, skip if any duplicates
                    digits = {d_slash, d_pipe, d_bracket, d_question, d_colon}
                    if len(digits) != 5:
                        continue
                    
                    # Example 1: // ? |[  -> ?:/
                    # a = '//' -> d_slash*10 + d_slash = 11*d_slash
                    # b = '|[' -> d_pipe*10 + d_bracket
                    # result = '?:/' -> d_question, d_colon, d_slash
                    a_val = d_slash * 10 + d_slash
                    b_val = d_pipe * 10 + d_bracket
                    expected_result = str(d_question) + str(d_colon) + str(d_slash)
                    
                    # Try all reversal combos
                    for rev_ops, rev_res in reversal_combos:
                        ra = a_val if not rev_ops else int(str(a_val).zfill(2)[::-1])
                        rb = b_val if not rev_ops else int(str(b_val).zfill(2)[::-1])
                        ra_s = f"{ra:02d}"
                        rb_s = f"{rb:02d}"
                        
                        for name, res in _common_candidates(ra, rb, ra_s, rb_s) + _rare_candidates(ra, rb, ra_s, rb_s):
                            fin = _rev(res) if rev_res else res
                            if fin == expected_result:
                                # Check example 2: )\ ? `|  -> ?':
                                # s0=')', s1='\', s3='`', s4='|'
                                # Need: mapping for ), \, `, |
                                # We have d_pipe for '|', but ), \, ` are new
                                print(f"  HIT! op={name}, rev_ops={rev_ops}, rev_res={rev_res}")
                                print(f"    /={d_slash}, |={d_pipe}, [={d_bracket}, ?={d_question}, :={d_colon}")
                                print(f"    a={a_val} b={b_val} -> {fin} (expected {expected_result})")
                                break

print("\nDone")
