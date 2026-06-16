import os
import sys
from transformers import AutoTokenizer

MODEL_PATH = "unsloth/Nemotron-3-Nano-30B-A3B"
print("Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("Tokenizer loaded successfully.")
    
    test_strings = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\nreasoning\n</think>\nresponse<|im_end|>"
    ]
    
    for s in test_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        tokens = tokenizer.convert_ids_to_tokens(ids)
        print(f"\nString: {repr(s)}")
        print(f"IDs   : {ids}")
        print(f"Tokens: {tokens}")
except Exception as e:
    print(f"Error: {e}")
