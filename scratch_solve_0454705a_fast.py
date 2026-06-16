import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from collections import defaultdict
from itertools import permutations
from src.solvers.equation_solver import _common_candidates, _rare_candidates, _rev

# Equations for 0454705a:
# Eq1: | ? ' | < = } : % ^   (op is ')
# Eq2: | ? + ? @ = + } ?     (op is +)
# Eq3: % < + ( } = + / (     (op is +)
# Eq4: < | - < @ = } / |     (op is -)
# Eq5: ( } ' } | = % } |     (op is ')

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

# Core symbols: |, ?, <, }, %, +, @, (, /, '
# We have 10 core symbols! Let's permute them over 10 digits (0-9).
# This is exactly 10! = 3.6 million permutations.

def solve():
    print("Searching for solutions...")
    count = 0
    # Core symbols: |, ?, <, }, %, +, @, (, /, '
    for p in permutations(range(10), 10):
        count += 1
        if count % 500000 == 0:
            print(f"  Checked {count} permutations...")
            
        d_bar, d_qmark, d_less, d_brace, d_percent, d_plus, d_at, d_left_paren, d_slash, d_quote = p
        
        # Check Eq2: | ? + ? @ = + } ?
        # LHS: | ?, ? @. Output: + } ?
        a2 = d_bar * 10 + d_qmark
        b2 = d_qmark * 10 + d_at
        c2 = d_plus * 100 + d_brace * 10 + d_qmark
        rules_eq2 = lookup.get((a2, b2, c2))
        if not rules_eq2:
            continue
            
        # Check Eq3: % < + ( } = + / (
        # LHS: % <, ( }. Output: + / (
        a3 = d_percent * 10 + d_less
        b3 = d_left_paren * 10 + d_brace
        c3 = d_plus * 100 + d_slash * 10 + d_left_paren
        rules_eq3 = lookup.get((a3, b3, c3))
        if not rules_eq3:
            continue
            
        # Intersect rules for op_plus
        plus_rules = set(rules_eq2) & set(rules_eq3)
        if not plus_rules:
            continue
            
        # Check Eq4: < | - < @ = } / |
        # LHS: < |, < @. Output: } / |
        a4 = d_less * 10 + d_bar
        b4 = d_less * 10 + d_at
        c4 = d_brace * 100 + d_slash * 10 + d_bar
        rules_eq4 = lookup.get((a4, b4, c4))
        if not rules_eq4:
            continue
            
        # Check Eq5: ( } ' } | = % } |
        # LHS: ( }, } |. Output: % } |
        a5 = d_left_paren * 10 + d_brace
        b5 = d_brace * 10 + d_bar
        c5 = d_percent * 100 + d_brace * 10 + d_bar
        rules_eq5 = lookup.get((a5, b5, c5))
        if not rules_eq5:
            continue
            
        # Intersect rules for op_quote (operator ')
        quote_rules = set(rules_eq5)
        
        # Check Eq1: | ? ' | < = } : % ^
        # LHS: | ?, | <. Output: } : % ^ (where :, ^ are free/unused, so they can be any digits)
        # Output has 4 digits, starts with d_brace, 3rd digit is d_percent.
        a1 = d_bar * 10 + d_qmark
        b1 = d_bar * 10 + d_less
        
        eq1_ok = False
        for rule in quote_rules:
            op_name, rev_ops, rev_res = rule
            candidates = get_candidates(a1, b1, rev_ops, rev_res)
            for name, res_str in candidates:
                if name == op_name and len(res_str) == 4 and res_str.isdigit():
                    if int(res_str[0]) == d_brace and int(res_str[2]) == d_percent:
                        # Find the two remaining digits for : and ^
                        d_colon = int(res_str[1])
                        d_caret = int(res_str[3])
                        # Since unique mapping, d_colon and d_caret must not equal any of the core mapping digits
                        # (wait, are they free but must be unique?)
                        # Actually, in unique solver, they should not duplicate any assigned digits.
                        core_digits = {d_bar, d_qmark, d_less, d_brace, d_percent, d_plus, d_at, d_left_paren, d_slash, d_quote}
                        # But wait! We have 10 core digits, which means all digits 0-9 are already used!
                        # So d_colon and d_caret MUST duplicate some core digits!
                        # This is a many-to-one duplicate mapping.
                        eq1_ok = True
                        quote_rules_sol = rule
                        d_colon_sol = d_colon
                        d_caret_sol = d_caret
                        break
            if eq1_ok:
                break
        if not eq1_ok:
            continue
            
        print("SOLUTION FOUND!")
        print(f"Mapping: |={d_bar}, ?={d_qmark}, <={d_less}, }}={d_brace}, %={d_percent}, +={d_plus}, @={d_at}, (={d_left_paren}, /={d_slash}, '={d_quote}")
        print(f"Free: :={d_colon_sol}, ^={d_caret_sol}")
        print(f"Op +: {list(plus_rules)[0]}")
        print(f"Op -: {rules_eq4[0]}")
        print(f"Op ': {quote_rules_sol}")
        return

solve()
