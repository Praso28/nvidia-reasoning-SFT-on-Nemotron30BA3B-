import re

with open("useful.txt", "r", encoding="utf-8", errors="ignore") as f:
    content = f.read()

# Let's search for keys like "GRAVITY", "ROMAN", "BINARY", "CIPHER", "trained by Donald" case-insensitively
keys = ["gravity", "roman", "binary", "cipher", "trained by donald", "rule 1"]
for key in keys:
    matches = [m.start() for m in re.finditer(re.escape(key), content, re.IGNORECASE)]
    print(f"Key '{key}': found {len(matches)} times. First few indices: {matches[:5]}")
    for idx in matches[:2]:
        start = max(0, idx - 100)
        end = min(len(content), idx + 200)
        print(f"--- Context around {idx} ---")
        print(repr(content[start:end]))
