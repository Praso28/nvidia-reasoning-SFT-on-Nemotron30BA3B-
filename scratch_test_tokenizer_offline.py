import os
import sys
from tokenizers import Tokenizer
from pathlib import Path

def main():
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print("Tokenizer loaded successfully.")
    
    test_strings = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\nreasoning\n</think>\nresponse<|im_end|>"
    ]
    
    for s in test_strings:
        encoding = tokenizer.encode(s, add_special_tokens=False)
        ids = encoding.ids
        tokens = encoding.tokens
        print(f"\nString: {repr(s)}")
        print(f"IDs   : {ids}")
        print(f"Tokens: {tokens}")

if __name__ == '__main__':
    main()
