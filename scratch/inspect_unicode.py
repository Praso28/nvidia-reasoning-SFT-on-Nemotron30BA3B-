import json
with open("project/donald_template_5_cipher_digit.json", "r", encoding="utf-8") as f:
    obj = json.load(f)
first_line = obj["prompt"].split("\n")[0]
print("First line:", repr(first_line))
for char in first_line:
    print(f"Char: {repr(char)}, Ord: {ord(char)}")
