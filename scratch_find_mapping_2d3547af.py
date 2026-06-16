import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.solvers.equation_solver import _all_candidates

# Equations for 2d3547af:
# Eq1: # } ` ) $ = } \   (op is ` )
# Eq2: $ < ( > / = ( ^ /   (op is ( )
# Eq3: ! } & # < = $ ) ^ }   (op is & )
# Eq4: > \ ` # # = ) $ <   (op is ` )
# Eq5: \ $ & \ \ = ) ) ^ )   (op is & )

# Digit symbols (excluding operators):
# !:0, #:1, $:2, (:3, ):4, /:5, <:6, >:7, \:8, ^:9, }:10
# Note: total 11 symbols.

symbols = ['!', '#', '$', '(', ')', '/', '<', '>', '\\', '^', '}']

# Let's write a simple backtracking search that loops over possible operator operations first:
# We know the operators are:
# op_backtick (for `): Eq1, Eq4
# op_paren (for (): Eq2
# op_amp (for &): Eq3, Eq5

from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

def get_candidates(a_val, b_val, rev_ops, rev_res):
    sa = f"{a_val:02d}"
    sb = f"{b_val:02d}"
    cta = sa[::-1] if rev_ops else sa
    ctb = sb[::-1] if rev_ops else sb
    cta_val = int(cta)
    ctb_val = int(ctb)
    out = {}
    for name, res in _common_candidates(cta_val, ctb_val, cta, ctb):
        out[name] = _rev(res) if rev_res else res
    for name, res in _rare_candidates(cta_val, ctb_val, cta, ctb):
        out[name] = _rev(res) if rev_res else res
    return out

# List of all possible operation names
all_ops = set()
for a in range(100):
    for b in range(100):
        cands = get_candidates(a, b, False, False)
        all_ops.update(cands.keys())
all_ops = sorted(list(all_ops))
print(f"Total operations available: {len(all_ops)}")

# We can search over reversal_combos
reversal_combos = [(True, True), (False, False), (True, False), (False, True)]

# Let's do a smart brute-force search.
# To be fast, let's assign values to symbols step-by-step and prune early.
# Order of assignment to maximize early pruning:
# Let's assign:
# \, $, ) ,^   (since Eq5 uses \, $, ), ^ and Eq3 uses !, }, &, #, <, $, ), ^, })
# Let's write the backtracking:

def solve():
    for rev_ops, rev_res in reversal_combos:
        print(f"Testing rev_ops={rev_ops}, rev_res={rev_res}...")
        # We can search for the operation name for & (op_amp)
        # Eq5 has inputs A = \ $, B = \ \ and output = ) ) ^ )
        # Let's search over op_amp names
        for op_amp in all_ops:
            # Let's check if there are any digits for \, $, ), ^ that satisfy Eq5 with op_amp
            for d_backslash in range(10):
                for d_dollar in range(10):
                    a_val = d_backslash * 10 + d_dollar
                    b_val = d_backslash * 10 + d_backslash
                    cands = get_candidates(a_val, b_val, rev_ops, rev_res)
                    if op_amp not in cands:
                        continue
                    res_str = cands[op_amp]
                    if len(res_str) != 4 or not res_str.isdigit():
                        continue
                    # This gives us candidates for ), ^
                    d_paren_r = int(res_str[0])
                    if int(res_str[1]) != d_paren_r or int(res_str[3]) != d_paren_r:
                        continue
                    d_caret = int(res_str[2])
                    
                    # We have assigned: \, $, ), ^
                    # Now let's try to assign other symbols
                    # Eq3: ! } & # < = $ ) ^ }
                    # Here, inputs A = ! }, B = # <. Operator is &. Output is $ ) ^ }
                    # Output is already fully determined! Output = d_dollar, d_paren_r, d_caret, d_brace
                    # Wait, d_brace is } which is the last character of the output!
                    # So we can try all values for d_brace (}) from 0 to 9, which determines the expected output.
                    for d_brace in range(10):
                        expected_out_eq3 = f"{d_dollar}{d_paren_r}{d_caret}{d_brace}"
                        # Now we need to find !, #, < such that A = ! }, B = # < under op_amp yields expected_out_eq3
                        for d_excl in range(10):
                            for d_hash in range(10):
                                for d_less in range(10):
                                    a_val_eq3 = d_excl * 10 + d_brace
                                    b_val_eq3 = d_hash * 10 + d_less
                                    cands_eq3 = get_candidates(a_val_eq3, b_val_eq3, rev_ops, rev_res)
                                    if cands_eq3.get(op_amp) != expected_out_eq3:
                                        continue
                                    
                                    # Now we have assigned: \, $, ), ^, }, !, #, <
                                    # We still need: ` (backtick), / (slash), > (greater), ( (left paren)
                                    # Let's loop over op_backtick (for `) and op_paren (for ()
                                    for op_backtick in all_ops:
                                        # Check Eq1: # } ` ) $ = } \
                                        # Inputs: A = # }, B = ) $. Output: } \
                                        a_val_eq1 = d_hash * 10 + d_brace
                                        b_val_eq1 = d_paren_r * 10 + d_dollar
                                        cands_eq1 = get_candidates(a_val_eq1, b_val_eq1, rev_ops, rev_res)
                                        if cands_eq1.get(op_backtick) != f"{d_brace}{d_backslash}":
                                            continue
                                            
                                        # Check Eq4: > \ ` # # = ) $ <
                                        # Inputs: A = > \, B = # #. Output: ) $ <
                                        # This determines > (d_greater) since A = > \, B = # #
                                        for d_greater in range(10):
                                            a_val_eq4 = d_greater * 10 + d_backslash
                                            b_val_eq4 = d_hash * 10 + d_hash
                                            cands_eq4 = get_candidates(a_val_eq4, b_val_eq4, rev_ops, rev_res)
                                            if cands_eq4.get(op_backtick) != f"{d_paren_r}{d_dollar}{d_less}":
                                                continue
                                                
                                            # Now we have >. We need / (d_slash) and ( (d_left_paren)
                                            # Eq2: $ < ( > / = ( ^ /
                                            # Inputs: A = $ <, B = > /. Operator is (. Output: ( ^ /
                                            # We know: $, <, > , ^.
                                            # So A = d_dollar * 10 + d_less. B = d_greater * 10 + d_slash.
                                            # Output = d_left_paren, d_caret, d_slash.
                                            for op_paren in all_ops:
                                                for d_slash in range(10):
                                                    for d_left_paren in range(10):
                                                        a_val_eq2 = d_dollar * 10 + d_less
                                                        b_val_eq2 = d_greater * 10 + d_slash
                                                        cands_eq2 = get_candidates(a_val_eq2, b_val_eq2, rev_ops, rev_res)
                                                        if cands_eq2.get(op_paren) == f"{d_left_paren}{d_caret}{d_slash}":
                                                            # Found a solution!
                                                            mapping = {
                                                                '\\': d_backslash, '$': d_dollar, ')': d_paren_r,
                                                                '^': d_caret, '}': d_brace, '!': d_excl,
                                                                '#': d_hash, '<': d_less, '>': d_greater,
                                                                '/': d_slash, '(': d_left_paren
                                                            }
                                                            # If unique, check if all mapped values are unique
                                                            is_unique_map = len(set(mapping.values())) == len(mapping)
                                                            print(f"SUCCESS! Unique={is_unique_map}")
                                                            print(f"Mapping: {mapping}")
                                                            print(f"Ops: & -> {op_amp}, ` -> {op_backtick}, ( -> {op_paren}")
                                                            return

solve()
