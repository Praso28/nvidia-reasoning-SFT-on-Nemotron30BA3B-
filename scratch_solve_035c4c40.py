import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Equations for 035c4c40:
# Eq1: # > * % < = / ( ` `   (op is *)
# Eq2: / ? - ` < = - <       (op is -)
# Eq3: | ` - > ( = - / ?     (op is -)
# Eq4: # # * | # = ( ( #     (op is *)
# Eq5: > ` * | > = / < |     (op is *)
# Eq6: ? < - ' # = ? ?       (op is -)

# Core symbols (9): #, >, <, /, (, `, ?, -, |
# Free symbols (2): %, '

core_syms = ['#', '>', '<', '/', '(', '`', '?', '-', '|']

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

# Let's brute force the core mapping: map core_syms to 9 distinct digits from 0-9
from itertools import permutations

def solve():
    # Loop over reversal combinations for op_star and op_minus
    # We can try all combinations:
    for rev_ops_star, rev_res_star in reversal_combos:
        for rev_ops_minus, rev_res_minus in reversal_combos:
            for op_star in all_ops:
                for op_minus in all_ops:
                    # To prune extremely fast, let's look at Eq4: # # * | # = ( ( #
                    # It only uses: #, |, (
                    # Let's loop over all possible digit assignments for #, |, ( (distinct)
                    for d_hash in range(10):
                        for d_bar in range(10):
                            if d_bar == d_hash: continue
                            for d_left_paren in range(10):
                                if d_left_paren == d_hash or d_left_paren == d_bar: continue
                                
                                a_val_eq4 = d_hash * 10 + d_hash
                                b_val_eq4 = d_bar * 10 + d_hash
                                cands_eq4 = get_candidates(a_val_eq4, b_val_eq4, rev_ops_star, rev_res_star)
                                if op_star not in cands_eq4:
                                    continue
                                if cands_eq4[op_star] != f"{d_left_paren}{d_left_paren}{d_hash}":
                                    continue
                                
                                # Now let's try to assign >, `, / (Eq5: > ` * | > = / < |)
                                # Eq5 uses: >, `, |, >. Output = /, <, |
                                # We know | (d_bar). We need to assign >, `, / , <.
                                # Let's loop over d_greater, d_backtick, d_slash, d_less
                                for d_greater in range(10):
                                    if d_greater in (d_hash, d_bar, d_left_paren): continue
                                    for d_backtick in range(10):
                                        if d_backtick in (d_hash, d_bar, d_left_paren, d_greater): continue
                                        for d_slash in range(10):
                                            if d_slash in (d_hash, d_bar, d_left_paren, d_greater, d_backtick): continue
                                            for d_less in range(10):
                                                if d_less in (d_hash, d_bar, d_left_paren, d_greater, d_backtick, d_slash): continue
                                                
                                                a_val_eq5 = d_greater * 10 + d_backtick
                                                b_val_eq5 = d_bar * 10 + d_greater
                                                cands_eq5 = get_candidates(a_val_eq5, b_val_eq5, rev_ops_star, rev_res_star)
                                                if cands_eq5.get(op_star) != f"{d_slash}{d_less}{d_bar}":
                                                    continue
                                                    
                                                # We have assigned: #, |, (, >, `, /, <
                                                # Remaining core symbols to assign: ?, -
                                                # Let's loop over d_qmark, d_minus
                                                for d_qmark in range(10):
                                                    if d_qmark in (d_hash, d_bar, d_left_paren, d_greater, d_backtick, d_slash, d_less): continue
                                                    for d_minus in range(10):
                                                        if d_minus in (d_hash, d_bar, d_left_paren, d_greater, d_backtick, d_slash, d_less, d_qmark): continue
                                                        
                                                        # Check Eq2: / ? - ` < = - <
                                                        # LHS: / ?, ` <. Output: - <.
                                                        a_val_eq2 = d_slash * 10 + d_qmark
                                                        b_val_eq2 = d_backtick * 10 + d_less
                                                        cands_eq2 = get_candidates(a_val_eq2, b_val_eq2, rev_ops_minus, rev_res_minus)
                                                        if cands_eq2.get(op_minus) != f"{d_minus}{d_less}":
                                                            continue
                                                            
                                                        # Check Eq3: | ` - > ( = - / ?
                                                        # LHS: | `, > (. Output: - / ?
                                                        a_val_eq3 = d_bar * 10 + d_backtick
                                                        b_val_eq3 = d_greater * 10 + d_left_paren
                                                        cands_eq3 = get_candidates(a_val_eq3, b_val_eq3, rev_ops_minus, rev_res_minus)
                                                        if cands_eq3.get(op_minus) != f"{d_minus}{d_slash}{d_qmark}":
                                                            continue
                                                            
                                                        # Found consistent core mapping!
                                                        # Now check Eq6 (query): ? < - ' # = ? ?
                                                        # LHS: ? <, ' #. Output: ? ?
                                                        # Since ' (d_quote) is free, we check if there exists ANY d_quote from 0-9
                                                        # (could be duplicate of core mapping digits)
                                                        # that satisfies Eq6:
                                                        for d_quote in range(10):
                                                            a_val_eq6 = d_qmark * 10 + d_less
                                                            b_val_eq6 = d_quote * 10 + d_hash
                                                            cands_eq6 = get_candidates(a_val_eq6, b_val_eq6, rev_ops_minus, rev_res_minus)
                                                            if cands_eq6.get(op_minus) == f"{d_qmark}{d_qmark}":
                                                                # Found it! Let's print
                                                                print("SOLUTION FOUND!")
                                                                print(f"Core mapping: #={d_hash}, >={d_greater}, <={d_less}, /={d_slash}, (={d_left_paren}, `={d_backtick}, ?={d_qmark}, -={d_minus}, |={d_bar}")
                                                                print(f"Free symbols: '={d_quote}")
                                                                print(f"Ops: * -> {op_star} (ops={rev_ops_star}, res={rev_res_star}), - -> {op_minus} (ops={rev_ops_minus}, res={rev_res_minus})")
                                                                return

solve()
