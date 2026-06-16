import sys
import traceback
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.traces.crypt_trace_v2 import generate_crypt_trace, TracingSolver
from src.parsers.prompt_parser import parse_prompt

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
>`+>> = `/
$>-`$ = <
&]+>` = !>>
`$+$] = !\\
]$+!& = !\\`
Now, determine the result for: ![+/[
"""
gt_ans = "</"

try:
    print("Parsing prompt...")
    parsed = parse_prompt(prompt)
    print("Parsed:", parsed)
    
    examples = parsed["examples"]
    question = parsed["question"]
    
    examples_parsed = []
    for ex in examples:
        inp = str(ex["input_value"])
        out = str(ex["output_value"])
        examples_parsed.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))
        
    q = str(question)
    query = (q[0], q[1], q[2], q[3], q[4])
    
    arith_examples = [ex for ex in examples_parsed]
    
    print("\nRunning unique=True solver...")
    solver = TracingSolver(arith_examples, query, unique=True, gt_ans=gt_ans)
    ans, info = solver.solve()
    print("Unique solve ans:", ans)
    print("Unique solve mapping/ops:", info)
    
    if ans is None:
        print("\nRunning unique=False solver...")
        solver = TracingSolver(arith_examples, query, unique=False, gt_ans=gt_ans)
        ans, info = solver.solve()
        print("Non-unique solve ans:", ans)
        
    print("\nCalling generate_crypt_trace...")
    trace = generate_crypt_trace(prompt, gt_ans=gt_ans)
    print("Trace generated:", trace is not None)
    if trace:
        print("Trace sample:\n", trace[:300])

except Exception as e:
    print("ERROR:", e)
    traceback.print_exc()
