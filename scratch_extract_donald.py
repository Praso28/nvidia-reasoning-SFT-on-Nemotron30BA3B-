with open("useful.txt", "r", encoding="utf-8", errors="ignore") as f:
    content = f.read()

import re

matches = [m.start() for m in re.finditer("trained by donald", content, re.IGNORECASE)]
print(f"Found {len(matches)} matches")

for idx in matches:
    # Let's find the start of the JSON object or line
    start = content.rfind("{", 0, idx)
    # Let's find the end of the JSON object
    end = content.find("}", idx)
    # Make sure we get a bit more context if it's nested
    depth = 0
    pos = start
    while pos < len(content):
        if content[pos] == "{":
            depth += 1
        elif content[pos] == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
        pos += 1
    
    print(f"\n==================== MATCH AT {idx} ====================")
    obj_str = content[start:end]
    try:
        obj = json.loads(obj_str)
        print("Category:", obj.get("category"))
        print("Prompt:", obj.get("prompt"))
        print("Completion preview:")
        print(obj.get("completion")[:600] + "\n...")
        print("Completion end preview:")
        print("..." + obj.get("completion")[-300:])
    except Exception as e:
        # If parsing fails, just print raw substring
        print("Raw substring:")
        print(obj_str[:1500] + "\n...")
        print("..." + obj_str[-500:])
