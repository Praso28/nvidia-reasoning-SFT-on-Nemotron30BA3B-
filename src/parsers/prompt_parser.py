"""Prompt parser module.

Parses raw prompt strings into examples (inputs and outputs) and target questions.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


def parse_prompt(prompt: str) -> Dict[str, Any]:
    """Parse a raw prompt string into a dictionary.

    Returns:
        dict: {
            "category": str,
            "examples": list[dict],  # list of {"input_value": str, "output_value": str}
            "question": str
        }
    """
    lines = [line.strip() for line in prompt.split("\n") if line.strip()]
    
    # 1) Detect Category
    category = "unknown"
    p_lower = prompt.lower()
    if "8-bit" in p_lower or "binary" in p_lower or (re.search(r"\bbit\b", p_lower) and "->" in p_lower):
        category = "bit_manipulation"
    elif "numeral" in p_lower or "roman" in p_lower or "write the number" in p_lower:
        category = "numeral"
    elif "convert" in p_lower or "m becomes" in p_lower or "measurement" in p_lower:
        category = "unit_conversion"
    elif "g*t^2" in p_lower or "falling" in p_lower or ("distance" in p_lower and "t" in p_lower):
        category = "gravity"
    elif "decrypt" in p_lower or "encryption" in p_lower or "decrypt the following" in p_lower:
        category = "cipher"
    elif "applied to equations" in p_lower or "/" in p_lower or "|" in p_lower or "=" in p_lower:
        # Distinguish between numeric equation and symbolic cryptarithm
        # Look for any example line and check if it contains digits
        has_digits = False
        for line in lines:
            if "=" in line and "now" not in line.lower() and "below" not in line.lower():
                parts = line.split("=")
                lhs = parts[0].strip()
                # Check if LHS matches number pattern like 34/44 or 52{43
                if re.search(r"\d+", lhs):
                    has_digits = True
                    break
        if has_digits:
            category = "equation"
        else:
            category = "cryptarithm"

    # 2) Extract Examples and Question
    examples: List[Dict[str, str]] = []
    question = ""

    if category == "bit_manipulation":
        # Examples format: 01010001 -> 11011101
        for line in lines:
            if "->" in line and "now" not in line.lower():
                parts = line.split("->")
                val_in = parts[0].strip()
                val_out = parts[1].strip()
                if re.fullmatch(r"[01]{8}", val_in) and re.fullmatch(r"[01]{8}", val_out):
                    examples.append({
                        "input_value": val_in,
                        "output_value": val_out
                    })
            elif "determine the output for:" in line:
                question = line.split("determine the output for:")[-1].strip()

    elif category == "cipher":
        # Examples format: ucoov pwgtfyoqg vorq yrjjoe -> queen discovers near valley
        for line in lines:
            if "->" in line and "now" not in line.lower():
                parts = line.split("->")
                examples.append({
                    "input_value": parts[0].strip(),
                    "output_value": parts[1].strip()
                })
            elif "decrypt the following text:" in line:
                question = line.split("decrypt the following text:")[-1].strip()

    elif category == "numeral":
        # Examples format: 11 -> XI
        for line in lines:
            if "->" in line and "now" not in line.lower():
                parts = line.split("->")
                examples.append({
                    "input_value": parts[0].strip(),
                    "output_value": parts[1].strip()
                })
            elif "write the number" in line:
                # Format: "Now, write the number 38 in the Wonderland numeral system."
                m = re.search(r"write the number\s+(\d+)", line)
                if m:
                    question = m.group(1)

    elif category == "unit_conversion":
        # Examples format: 10.08 m becomes 6.69
        for line in lines:
            if "becomes" in line and "now" not in line.lower():
                parts = line.split("becomes")
                examples.append({
                    "input_value": parts[0].replace("m", "").strip(),
                    "output_value": parts[1].replace("m", "").strip()
                })
            elif "convert the following measurement:" in line:
                val = line.split("convert the following measurement:")[-1].replace("m", "").strip()
                question = val

    elif category == "gravity":
        # Examples format: For t = 1.37s, distance = 14.92 m
        for line in lines:
            if "t =" in line and "distance =" in line and "now" not in line.lower():
                t_match = re.search(r"t\s*=\s*(\d+(?:\.\d+)?)s", line)
                d_match = re.search(r"distance\s*=\s*(\d+(?:\.\d+)?)", line)
                if t_match and d_match:
                    examples.append({
                        "input_value": t_match.group(1),
                        "output_value": d_match.group(1)
                    })
            elif "determine the falling distance for t =" in line:
                m = re.search(r"t\s*=\s*(\d+(?:\.\d+)?)s", line)
                if m:
                    question = m.group(1)

    elif category in ("equation", "cryptarithm"):
        # Examples format: lhs = rhs
        for line in lines:
            if "=" in line and "now" not in line.lower() and "below" not in line.lower():
                parts = line.split("=")
                examples.append({
                    "input_value": parts[0].strip(),
                    "output_value": parts[1].strip()
                })
            elif "determine the result for:" in line:
                question = line.split("determine the result for:")[-1].strip()

    return {
        "category": category,
        "examples": examples,
        "question": question
    }
