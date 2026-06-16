import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.solvers.equation_solver import _all_candidates

# Equations for 035c4c40:
# Eq1: # > * % < = / ( ` `   (op is *)
# Eq2: / ? - ` < = - <       (op is -)
# Eq3: | ` - > ( = - / ?     (op is -)
# Eq4: # # * | # = ( ( #     (op is *)
# Eq5: > ` * | > = / < |     (op is *)
# Eq6: ? < - ' # = ? ?       (op is -)

# Symbols:
# #:0, >:1, %:2, <:3, /:4, (:5, `:6, ?:7, -:8, |:9, ':10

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

reversal_combos = [(True, True), (False, False), (True, False), (False, True)]

def solve():
    for rev_ops, rev_res in reversal_combos:
        print(f"Testing rev_ops={rev_ops}, rev_res={rev_res}...")
        # Search over operation for * (op_star) and - (op_minus)
        for op_minus in all_ops:
            # We can start with Eq6: ? < - ' # = ? ?
            # And Eq2: / ? - ` < = - <
            # And Eq3: | ` - > ( = - / ?
            # Notice that Eq6 has LHS = ? <, ' # and RHS = ? ?
            # This is a strong constraint on ?, <, ', #
            for d_qmark in range(10):
                for d_less in range(10):
                    for d_quote in range(10):
                        for d_hash in range(10):
                            a_val_eq6 = d_qmark * 10 + d_less
                            b_val_eq6 = d_quote * 10 + d_hash
                            cands_eq6 = get_candidates(a_val_eq6, b_val_eq6, rev_ops, rev_res)
                            if op_minus not in cands_eq6:
                                continue
                            if cands_eq6[op_minus] != f"{d_qmark}{d_qmark}":
                                continue
                            
                            # Now let's try to assign other symbols
                            # Eq4: # # * | # = ( ( #
                            # LHS = # #, | #. RHS = ( ( #
                            # Since we know #, we can search for | (d_bar) and ( (d_left_paren)
                            # under all possible op_star operations
                            for op_star in all_ops:
                                for d_bar in range(10):
                                    a_val_eq4 = d_hash * 10 + d_hash
                                    b_val_eq4 = d_bar * 10 + d_hash
                                    cands_eq4 = get_candidates(a_val_eq4, b_val_eq4, rev_ops, rev_res)
                                    if op_star not in cands_eq4:
                                        continue
                                    res_str_eq4 = cands_eq4[op_star]
                                    if len(res_str_eq4) != 3 or not res_str_eq4.isdigit():
                                        continue
                                    d_left_paren = int(res_str_eq4[0])
                                    if int(res_str_eq4[1]) != d_left_paren or int(res_str_eq4[2]) != d_hash:
                                        continue
                                        
                                    # We have assigned: ?, <, ', #, |, (
                                    # We still need: ` (backtick), / (slash), - (minus_digit), > (greater), % (percent)
                                    # Let's check Eq2: / ? - ` < = - <
                                    # Here, A = / ?, B = ` <. Output = - <.
                                    # Output has length 2, second char is <. First char is the digit symbol -.
                                    # Let's search for / (d_slash), ` (d_backtick), - (d_minus_digit)
                                    for d_slash in range(10):
                                        for d_backtick in range(10):
                                            for d_minus_digit in range(10):
                                                a_val_eq2 = d_slash * 10 + d_qmark
                                                b_val_eq2 = d_backtick * 10 + d_less
                                                cands_eq2 = get_candidates(a_val_eq2, b_val_eq2, rev_ops, rev_res)
                                                if cands_eq2.get(op_minus) != f"{d_minus_digit}{d_less}":
                                                    continue
                                                    
                                                # Check Eq3: | ` - > ( = - / ?
                                                # LHS = | `, > (. Output = - / ?
                                                # We know |, `, (, -, /, ?
                                                # This determines > (d_greater)
                                                for d_greater in range(10):
                                                    a_val_eq3 = d_bar * 10 + d_backtick
                                                    b_val_eq3 = d_greater * 10 + d_left_paren
                                                    cands_eq3 = get_candidates(a_val_eq3, b_val_eq3, rev_ops, rev_res)
                                                    if cands_eq3.get(op_minus) != f"{d_minus_digit}{d_slash}{d_qmark}":
                                                        continue
                                                        
                                                    # Check Eq5: > ` * | > = / < |
                                                    # LHS = > `, | >. Output = / < |
                                                    # We know >, `, |, / , <.
                                                    a_val_eq5 = d_greater * 10 + d_backtick
                                                    b_val_eq5 = d_bar * 10 + d_greater
                                                    cands_eq5 = get_candidates(a_val_eq5, b_val_eq5, rev_ops, rev_res)
                                                    if cands_eq5.get(op_star) != f"{d_slash}{d_less}{d_bar}":
                                                        continue
                                                        
                                                    # Check Eq1: # > * % < = / ( ` `
                                                    # LHS = # >, % <. Output = / ( ` `
                                                    # We need to find % (d_percent)
                                                    for d_percent in range(10):
                                                        a_val_eq1 = d_hash * 10 + d_greater
                                                        b_val_eq1 = d_percent * 10 + d_less
                                                        cands_eq1 = get_candidates(a_val_eq1, b_val_eq1, rev_ops, rev_res)
                                                        if cands_eq1.get(op_star) == f"{d_slash}{d_left_paren}{d_backtick}{d_backtick}":
                                                            mapping = {
                                                                '#': d_hash, '>': d_greater, '%': d_percent,
                                                                '<': d_less, '/': d_slash, '(': d_left_paren,
                                                                '`': d_backtick, '?': d_qmark, '-': d_minus_digit,
                                                                '|': d_bar, "'": d_quote
                                                            }
                                                            is_unique_map = len(set(mapping.values())) == len(mapping)
                                                            print(f"SUCCESS! Unique={is_unique_map}")
                                                            print(f"Mapping: {mapping}")
                                                            print(f"Ops: * -> {op_star}, - -> {op_minus}")
                                                            return

solve()
