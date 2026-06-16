import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from project.src.solvers.cryptarithm_solver import Solver
from project.src.parsers.prompt_parser import parse_prompt

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
\\^+|| = &|)
^\\+&# = "&
&}-&& = &
^%+\\@ = &@\\
|%+\\@ = &^\\
Now, determine the result for: #}-#^"""

gt_ans = "#"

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

arith_examples = [ex for ex in examples_parsed]

solver = Solver(arith_examples, query, unique=True, gt_ans=gt_ans)
# Override limit
solver.limit_unique = 10000000
print("Ordered symbols:", solver.ordered_symbols)
ans, info = solver.solve()
print("Result with 10M limit:", ans)
print("Calls:", solver.calls)
