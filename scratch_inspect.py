"""Test the DROP OPERATOR hypothesis for cryptarithm:
For operator X: output = a0 + a1 + b0 + b1 (just drop the operator char at position 2)
But with SUBSTITUTION."""
import pandas as pd
import re
from collections import defaultdict, Counter

df = pd.read_csv("f:/D_backup/Work/Nemotron/train.csv")

all_rows = []
for _, row in df.iterrows():
    prompt = str(row["prompt"])
    if "transformation rules" not in prompt.lower():
        continue
    lines = [l.strip() for l in prompt.split("\n") if l.strip()]
    
    examples = []
    question = ""
    for line in lines:
        if "=" in line and "now" not in line.lower() and "below" not in line.lower() and "alice" not in line.lower():
            parts = line.split("=")
            if len(parts) == 2:
                examples.append((parts[0].strip(), parts[1].strip()))
        elif "determine the result for:" in line.lower():
            question = line.split(":")[-1].strip()
    
    has_digits = any(re.search(r"\d", ex[0]) for ex in examples)
    if has_digits:
        continue
    
    all_rows.append({
        "id": row["id"],
        "answer": row["answer"],
        "examples": examples,
        "question": question,
    })

# COMPREHENSIVE APPROACH:
# For each problem, for each operator:
# 1. Determine the PERMUTATION (which positions of a0,a1,b0,b1 go to output, in what order)
# 2. Determine the SUBSTITUTION (char->char mapping)
# 3. The key: the SUBSTITUTION might be SHARED across all operators in the problem
#    but the PERMUTATION is per-operator

# Let's try a simpler but broader approach:
# For each operator with multiple examples, determine the permutation
# Then build the char substitution table from ALL operators
# Then apply to question

from itertools import permutations

def solve_problem(examples, question, answer):
    """Comprehensive solver using per-operator permutation + global substitution."""
    by_op = defaultdict(list)
    for inp, out in examples:
        if len(inp) == 5:
            a0, a1, op, b0, b1 = inp[0], inp[1], inp[2], inp[3], inp[4]
            by_op[op].append(([a0, a1, b0, b1], out))
    
    # For question, handle variable lengths
    q = question
    q_op = None
    q_chars = None
    if len(q) == 5:
        q_op = q[2]
        q_chars = [q[0], q[1], q[3], q[4]]
    elif len(q) == 4:
        # Could be: operator is implicit or question has different structure
        # Try: the question operator might be at position 1 or 2
        # Check which operators appear in examples
        all_ops = set(by_op.keys())
        for pos in [0, 1, 2, 3]:
            if q[pos] in all_ops:
                q_op = q[pos]
                q_chars = [q[j] for j in range(4) if j != pos]
                break
        if q_op is None and len(q) == 4:
            # Maybe the 4-char question is already without operator
            # Try each operator from examples as the implicit operator
            for test_op in by_op.keys():
                q_op = test_op
                q_chars = list(q)  # 4 chars, no operator
                break
    elif len(q) == 3:
        # 3-char question without explicit operator
        all_ops = set(by_op.keys())
        for pos in [0, 1, 2]:
            if q[pos] in all_ops:
                q_op = q[pos]
                remaining = [q[j] for j in range(3) if j != pos]
                # Pad to 4 chars? Or the operator produces 3-char output from 2-char input?
                q_chars = remaining
                break
    elif len(q) == 2:
        all_ops = set(by_op.keys())
        for pos in [0, 1]:
            if q[pos] in all_ops:
                q_op = q[pos]
                q_chars = [q[1-pos]]
                break
    elif len(q) == 1:
        all_ops = set(by_op.keys())
        if q in all_ops:
            q_op = q
            q_chars = []
    
    if q_op is None or q_chars is None:
        return None, "cannot_parse_q"
    
    # For each operator, find valid permutations
    all_perm_sets = {
        4: list(permutations(range(4))),
        3: list(permutations(range(4), 3)),
        2: list(permutations(range(4), 2)),
        1: [(i,) for i in range(4)],
        0: [()],
    }
    
    # Determine per-operator permutations with substitution
    op_solutions = {}  # op -> list of (perm, char_map)
    
    for op, op_exs in by_op.items():
        out_lens = [len(out) for _, out in op_exs]
        if len(set(out_lens)) != 1:
            continue
        out_len = out_lens[0]
        
        if out_len not in all_perm_sets:
            continue
        
        perms = all_perm_sets[out_len]
        valid_solutions = []
        
        for perm in perms:
            char_map = {}
            consistent = True
            
            for chars, out in op_exs:
                if len(perm) != len(out):
                    consistent = False
                    break
                permuted = [chars[p] for p in perm]
                for in_c, out_c in zip(permuted, list(out)):
                    if in_c in char_map:
                        if char_map[in_c] != out_c:
                            consistent = False
                            break
                    else:
                        char_map[in_c] = out_c
                if not consistent:
                    break
            
            if consistent:
                valid_solutions.append((perm, dict(char_map)))
        
        op_solutions[op] = valid_solutions
    
    # Try to solve: for the question operator, try each valid solution
    if q_op not in op_solutions or not op_solutions[q_op]:
        # Try to find any operator that works as a fallback
        return None, "no_solution_for_q_op"
    
    best_predictions = []
    
    for q_perm, q_map in op_solutions[q_op]:
        # Start with q_map, extend with other operators' maps
        global_map = dict(q_map)
        
        for op, solutions in op_solutions.items():
            if op == q_op:
                continue
            for perm, cmap in solutions:
                merge_ok = True
                for k, v in cmap.items():
                    if k in global_map:
                        if global_map[k] != v:
                            merge_ok = False
                            break
                    else:
                        pass  # Will add below
                if merge_ok:
                    for k, v in cmap.items():
                        global_map[k] = v
                    break
        
        # Apply q_perm + global_map to question
        if len(q_chars) < len(q_perm):
            continue
            
        if len(q_perm) <= len(q_chars) and all(p < len(q_chars) for p in q_perm):
            permuted_q = [q_chars[p] for p in q_perm]
        else:
            permuted_q = None
        if permuted_q is None:
            continue
        
        predicted = ""
        all_known = True
        for c in permuted_q:
            if c in global_map:
                predicted += global_map[c]
            else:
                all_known = False
                break
        
        if all_known and predicted:
            best_predictions.append(predicted)
    
    if best_predictions:
        # Return the first valid prediction
        return best_predictions[0], "solved"
    
    return None, "incomplete_char_map"

# Run on all problems
correct = 0
wrong = 0
total_predicted = 0
status_counter = Counter()

for row in all_rows:
    predicted, status = solve_problem(row["examples"], row["question"], row["answer"])
    status_counter[status] += 1
    
    if predicted is not None:
        total_predicted += 1
        if predicted == row["answer"]:
            correct += 1
        else:
            wrong += 1

print(f"=== COMPREHENSIVE SOLVER RESULTS ===")
print(f"Predicted: {total_predicted}/{len(all_rows)} ({100*total_predicted/len(all_rows):.1f}%)")
print(f"Correct: {correct}/{len(all_rows)} ({100*correct/len(all_rows):.1f}%)")
print(f"Wrong: {wrong}")
print(f"\nStatus breakdown:")
for status, count in sorted(status_counter.items(), key=lambda x: -x[1]):
    print(f"  {status}: {count}")

# Show some wrong predictions
print(f"\n=== WRONG PREDICTIONS (first 10) ===")
count = 0
for row in all_rows:
    predicted, status = solve_problem(row["examples"], row["question"], row["answer"])
    if predicted is not None and predicted != row["answer"]:
        if count < 10:
            print(f"  ID={row['id']}, predicted='{predicted}', actual='{row['answer']}', q='{row['question']}'")
            for inp, out in row["examples"][:3]:
                print(f"    {inp} = {out}")
            count += 1
