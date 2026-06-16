import json
from tokenizers import Tokenizer
from pathlib import Path

def main():
    v7_path = Path("f:/D_backup/Work/Nemotron/project/training/sft_dataset_v7.jsonl")
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")

    print(f"Loading offline tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    if not v7_path.exists():
        print(f"Error: {v7_path} does not exist!")
        return

    PROMPT_SUFFIX = (
        "\nPlease put your final answer inside `\\boxed{}`. "
        "For example: `\\boxed{your answer}`"
    )

    count = 0
    over_limit_count = 0
    cryptarithms_count = 0
    others_count = 0
    
    with open(v7_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                count += 1
                entry = json.loads(line)
                
                # Check category
                cat = entry.get("category", "unknown")
                if cat == "cryptarithm":
                    cryptarithms_count += 1
                    # Double check if backtracking assumptions are in the completion
                    completion = entry["completion"]
                    if "Start search with backtracking:" not in completion:
                        print(f"Warning: Cryptarithm {entry['id']} completion lacks backtracking search text!")
                else:
                    others_count += 1

                # Check token length
                prompt_str = f"<|im_start|>user\n{entry['prompt']}{PROMPT_SUFFIX}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                completion = entry["completion"]
                if completion.startswith("<think>\n"):
                    completion = completion[len("<think>\n"):]
                elif completion.startswith("<think>"):
                    completion = completion[len("<think>"):]
                if not completion.endswith("<|im_end|>"):
                    completion += "<|im_end|>"
                    
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False).ids
                comp_ids = tokenizer.encode(completion, add_special_tokens=False).ids
                
                total_len = len(prompt_ids) + len(comp_ids)
                if total_len > 7682:
                    over_limit_count += 1
                    print(f"Entry {idx} (ID {entry['id']}) exceeds limit: {total_len} tokens")

    print("\n--- VALIDATION RESULTS ---")
    print(f"Total entries:         {count}")
    print(f"Cryptarithms checked:  {cryptarithms_count}")
    print(f"Others checked:        {others_count}")
    print(f"Over-limit count:      {over_limit_count}")
    
    if count == 17939 and over_limit_count == 0:
        print("SUCCESS: Dataset validation passed perfectly!")
    else:
        print("FAILURE: Dataset validation failed!")

if __name__ == "__main__":
    main()
