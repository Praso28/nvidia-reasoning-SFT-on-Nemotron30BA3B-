import json
import re

with open("useful.txt", "r", encoding="utf-8", errors="ignore") as f:
    content = f.read()

matches = [m.start() for m in re.finditer("trained by donald", content, re.IGNORECASE)]
print(f"Found {len(matches)} matches")

for i, idx in enumerate(matches):
    start = content.rfind("{", 0, idx)
    depth = 0
    pos = start
    end = None
    while pos < len(content):
        if content[pos] == "{":
            depth += 1
        elif content[pos] == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
        pos += 1
    
    if end is not None:
        obj_str = content[start:end]
        try:
            obj = json.loads(obj_str)
            cat = obj.get("category")
            # Write to a separate file for each template
            out_filename = f"project/donald_template_{i}_{cat}.json"
            with open(out_filename, "w", encoding="utf-8") as out_f:
                json.dump(obj, out_f, indent=2, ensure_ascii=False)
            print(f"Saved match {i} ({cat}) to {out_filename}")
        except Exception as e:
            print(f"Failed to parse match {i}: {e}")
