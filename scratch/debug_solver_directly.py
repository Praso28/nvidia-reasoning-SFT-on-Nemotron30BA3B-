import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.parsers.prompt_parser import parse_prompt
from src.solvers.cryptarithm_solver import Solver, is_concat

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
^/-<[ = -#`
[/*<` = /^<`
<!+#< = ^/
``*<" = /)^"
/!-/^ = -/
Now, determine the result for: [#-$["""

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

arith_examples = [ex for ex in examples_parsed if not is_concat(ex)]

print("Number of arith_examples:", len(arith_examples))
print("Query:", query)

# Solve with unique=True
solver = Solver(arith_examples, query, unique=True, gt_ans="-`^")
ans, info = solver.solve()
print("Unique solver result:", ans)
print("Unique solver info:", info)
print("Unique solver calls:", solver.calls)

# Solve with unique=False
solver2 = Solver(arith_examples, query, unique=False, gt_ans="-`^")
ans2, info2 = solver2.solve()
print("Non-unique solver result:", ans2)
print("Non-unique solver info:", info2)
print("Non-unique solver calls:", solver2.calls)
