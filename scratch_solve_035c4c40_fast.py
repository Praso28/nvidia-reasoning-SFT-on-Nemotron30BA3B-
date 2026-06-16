import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from collections import defaultdict
from itertools import permutations
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Equations for 035c4c40:
# Eq1: # > * % < = / ( ` `   (op is *)
# Eq2: / ? - ` < = - <       (op is -)
# Eq3: | ` - > ( = - / ?     (op is -)
# Eq4: # # * | # = ( ( #     (op is *)
# Eq5: > ` * | > = / < |     (op is *)
# Eq6: ? < - ' # = ? ?       (op is -)

reversal_combos = [(True, True), (False, False), (True, False), (False, True)]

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

print("Building lookup table...")
lookup = defaultdict(list)
for a in range(100):
    for b in range(100):
        for rev_ops, rev_res in reversal_combos:
            for name, res_str in get_candidates(a, b, rev_ops, rev_res):
                if res_str.isdigit():
                    lookup[(a, b, int(res_str))].append((name, rev_ops, rev_res))
print(f"Lookup table built. Entries: {len(lookup)}")

core_syms = ['#', '>', '<', '/', '(', '`', '?', '-', '|']

def solve():
    print("Searching for solutions...")
    count = 0
    # Permute 9 core symbols over 10 digits
    for p in permutations(range(10), 9):
        count += 1
        if count % 500000 == 0:
            print(f"  Checked {count} permutations...")
            
        d_hash, d_greater, d_less, d_slash, d_left_paren, d_backtick, d_qmark, d_minus, d_bar = p
        
        # Check Eq4: # # * | # = ( ( #
        a4 = d_hash * 11
        b4 = d_bar * 10 + d_hash
        c4 = d_left_paren * 110 + d_hash
        rules_eq4 = lookup.get((a4, b4, c4))
        if not rules_eq4:
            continue
            
        # Check Eq5: > ` * | > = / < |
        a5 = d_greater * 10 + d_backtick
        b5 = d_bar * 10 + d_greater
        c5 = d_slash * 100 + d_less * 10 + d_bar
        rules_eq5 = lookup.get((a5, b5, c5))
        if not rules_eq5:
            continue
            
        # Intersect rules for op_star
        star_rules = set(rules_eq4) & set(rules_eq5)
        if not star_rules:
            continue
            
        # Check Eq2: / ? - ` < = - <
        a2 = d_slash * 10 + d_qmark
        b2 = d_backtick * 10 + d_less
        c2 = d_minus * 10 + d_less
        rules_eq2 = lookup.get((a2, b2, c2))
        if not rules_eq2:
            continue
            
        # Check Eq3: | ` - > ( = - / ?
        a3 = d_bar * 10 + d_backtick
        b3 = d_greater * 10 + d_left_paren
        c3 = d_minus * 100 + d_slash * 10 + d_qmark
        rules_eq3 = lookup.get((a3, b3, c3))
        if not rules_eq3:
            continue
            
        # Intersect rules for op_minus
        minus_rules = set(rules_eq2) & set(rules_eq3)
        if not minus_rules:
            continue
            
        # Check Eq1: # > * % < = / ( ` `
        # LHS: # >, % <. RHS: / ( ` `
        # % (d_percent) can be any digit from 0-9
        a1 = d_hash * 10 + d_greater
        c1 = d_slash * 1000 + d_left_paren * 100 + d_backtick * 11
        eq1_ok = False
        d_percent_sol = None
        star_rule_sol = None
        for d_percent in range(10):
            b1 = d_percent * 10 + d_less
            cand_rules = lookup.get((a1, b1, c1))
            if cand_rules:
                matching = star_rules & set(cand_rules)
                if matching:
                    eq1_ok = True
                    d_percent_sol = d_percent
                    star_rule_sol = list(matching)[0]
                    break
        if not eq1_ok:
            continue
            
        # Check Eq6: ? < - ' # = ? ?
        # LHS: ? <, ' #. RHS: ? ?
        # ' (d_quote) can be any digit from 0-9
        a6 = d_qmark * 10 + d_less
        c6 = d_qmark * 11
        eq6_ok = False
        d_quote_sol = None
        minus_rule_sol = None
        for d_quote in range(10):
            b6 = d_quote * 10 + d_hash
            cand_rules = lookup.get((a6, b6, c6))
            if cand_rules:
                matching = minus_rules & set(cand_rules)
                if matching:
                    eq6_ok = True
                    d_quote_sol = d_quote
                    minus_rule_sol = list(matching)[0]
                    break
        if not eq6_ok:
            continue
            
        print("SOLUTION FOUND!")
        print(f"Mapping: #={d_hash}, >={d_greater}, <={d_less}, /={d_slash}, (={d_left_paren}, `={d_backtick}, ?={d_qmark}, -={d_minus}, |={d_bar}")
        print(f"Free: %={d_percent_sol}, '={d_quote_sol}")
        print(f"Op *: {star_rule_sol}")
        print(f"Op -: {minus_rule_sol}")
        return

solve()
