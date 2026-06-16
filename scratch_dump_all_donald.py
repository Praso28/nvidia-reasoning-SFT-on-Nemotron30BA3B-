import glob
import json

files = sorted(glob.glob("project/donald_template_*.json"))
for fn in files:
    with open(fn, "r", encoding="utf-8") as f:
        obj = json.load(f)
    print(f"\n==================== {fn} ====================")
    print("PROMPT:")
    print(obj.get("prompt"))
    print("COMPLETION:")
    print(obj.get("completion"))
    print("-" * 50)
