import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from project.src.solvers.cryptarithm_solver import Solver
from project.src.parsers.prompt_parser import parse_prompt

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
^/-<[ = -#`
[/*<` = /^<`
<!+#< = ^/
``*<" = /)^"
/!-/^ = -/
Now, determine the result for: [#-$["""

gt_ans = "[#$[" # wait, is gt_ans correct, or is the solver finding a mathematically valid solution?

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

# Let's solve without gt_ans to see if there is a unique solution
solver = Solver(arith_examples, query, unique=True, gt_ans=None)
ans, info = solver.solve()
print("Result without gt_ans:", ans)
print("Mapping/ops:", info)

# Let's solve with gt_ans to see if it finds it consistent
solver2 = Solver(arith_examples, query, unique=True, gt_ans=gt_ans)
ans2, info2 = solver2.solve()
print("Result with gt_ans:", ans2)
