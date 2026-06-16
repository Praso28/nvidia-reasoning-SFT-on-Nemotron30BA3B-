import json
from transformers import AutoTokenizer
from pathlib import Path

# Load tokenizer from the local folder
tokenizer_dir = Path("f:/D_backup/Work/Nemotron/nemotron")
tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)

NEMOTRON_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% if enable_thinking %}"
    "{{ '<think>\\n' }}"
    "{% endif %}"
    "{% endif %}"
)
tokenizer.chat_template = NEMOTRON_CHAT_TEMPLATE

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)

# Example entry from SFT dataset
entry = {
    "prompt": "What is 2 + 2?",
    "completion": "<think>\nLet's calculate 2 + 2. It is 4.\n</think>\n\\boxed{4}"
}

# 1. Process prompt using apply_chat_template
messages = [{"role": "user", "content": entry["prompt"] + PROMPT_SUFFIX}]
res_prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=True,
)
if isinstance(res_prompt, dict):
    prompt_ids = res_prompt["input_ids"]
elif hasattr(res_prompt, "input_ids"):
    prompt_ids = res_prompt.input_ids
else:
    prompt_ids = res_prompt

# 2. Process completion by stripping <think>\n and appending <|im_end|>
completion = entry["completion"]
if completion.startswith("<think>\n"):
    completion = completion[len("<think>\n"):]
elif completion.startswith("<think>"):
    completion = completion[len("<think>"):]

if not completion.endswith("<|im_end|>"):
    completion = completion + "<|im_end|>"

res_completion = tokenizer.encode(completion, add_special_tokens=False)
if isinstance(res_completion, dict):
    completion_ids = res_completion["input_ids"]
elif hasattr(res_completion, "input_ids"):
    completion_ids = res_completion.input_ids
else:
    completion_ids = res_completion

# 3. Combine
input_ids = list(prompt_ids) + list(completion_ids)
labels = [-100] * len(prompt_ids) + list(completion_ids)

print("Combined decoded text:")
print(repr(tokenizer.decode(input_ids)))
print("\nUnmasked (loss) decoded text:")
unmasked_ids = [token for token, label in zip(input_ids, labels) if label != -100]
print(repr(tokenizer.decode(unmasked_ids)))
