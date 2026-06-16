import json
from src.parsers.prompt_parser import parse_prompt

with open("project/donald_template_5_cipher_digit.json", "r", encoding="utf-8") as f:
    obj = json.load(f)

parsed = parse_prompt(obj["prompt"])
print("PARSED EXAMPLES:")
for ex in parsed["examples"]:
    print(f"input: {repr(ex['input_value'])}, output: {repr(ex['output_value'])}")
print("QUESTION:", repr(parsed["question"]))
