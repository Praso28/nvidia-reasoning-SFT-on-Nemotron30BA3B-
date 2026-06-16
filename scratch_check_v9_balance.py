import json
import re
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

def main():
    project_dir = Path(__file__).parent.resolve()
    v9_path = project_dir / "training/sft_dataset_v9.jsonl"
    tokenizer_path = Path("f:/D_backup/Work/Nemotron/nemotron/tokenizer.json")
    
    if not v9_path.exists():
        print(f"Error: {v9_path} does not exist.")
        return
        
    print(f"Loading tokenizer...")
    try:
        from transformers import AutoTokenizer
        # Try local first if there is any cached, or download
        tokenizer = AutoTokenizer.from_pretrained("unsloth/Nemotron-3-Nano-30B-A3B", trust_remote_code=True)
        print("Tokenizer loaded successfully.")
    except Exception as e:
        print(f"Transformers tokenizer load failed ({e}). Using character-based length approximation (char_count / 3.5).")
        class ApproxTokenizer:
            def encode(self, text, add_special_tokens=False):
                class DummyIds:
                    def __init__(self, t):
                        self.ids = [0] * int(len(t) / 3.5)
                return DummyIds(text)
        tokenizer = ApproxTokenizer()
    
    print(f"Loading v9 dataset from {v9_path}...")
    with open(v9_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    print(f"Loaded {len(entries)} entries. Auditing...")
    
    categories = Counter()
    lengths = []
    over_limit = 0
    wrong_answers = 0
    missing_box = 0
    helper_count = 0
    core_count = 0
    
    for idx, e in enumerate(entries):
        prompt = e.get("prompt", "")
        completion = e.get("completion", "")
        gt = str(e.get("ground_truth", "")).strip()
        
        # Determine category/type
        pid = e.get("id", f"idx_{idx}")
        is_helper = "helper" in e.get("category", "") or not gt or pid.startswith("add_") or "sample input" in prompt
        
        category = e.get("category", "unknown")
        categories[category] += 1
        
        if is_helper:
            helper_count += 1
        else:
            core_count += 1
            
        # Check token length
        # Approximate template length wrapper
        prompt_str = f"<|im_start|>user\n{prompt}\nPlease put your final answer inside `\\boxed{{}}`. For example: `\\boxed{{your answer}}`<|im_end|>\n<|im_start|>assistant\n<think>\n"
        comp_str = completion
        if not comp_str.endswith("<|im_end|>"):
            comp_str += "<|im_end|>"
            
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(comp_str, add_special_tokens=False)
        p_len = len(p_ids.ids) if hasattr(p_ids, "ids") else len(p_ids)
        c_len = len(c_ids.ids) if hasattr(c_ids, "ids") else len(c_ids)
        tot = p_len + c_len
        lengths.append(tot)
        
        if tot > 7680:
            over_limit += 1
            
        # Check answer
        if not is_helper:
            idx = completion.rfind(r"\boxed{")
            if idx == -1:
                missing_box += 1
            else:
                pred = completion[idx + len(r"\boxed{"):]
                pred = pred.rstrip()
                if pred.endswith("<|im_end|>"):
                    pred = pred[:-10].rstrip()
                if pred.endswith("}"):
                    pred = pred[:-1]
                pred = pred.strip()
                if pred.lower() != gt.lower():
                    wrong_answers += 1
                    if wrong_answers < 15:
                        print(f"Mismatch: ID={pid}, Pred={repr(pred)}, GT={repr(gt)}")

    print("\n=== AUDIT RESULTS ===")
    print(f"Total entries: {len(entries)}")
    print(f"Core entries: {core_count}")
    print(f"Helper entries: {helper_count}")
    print(f"Entries exceeding 7680 token limit: {over_limit}")
    print(f"Entries with wrong answers (vs ground truth): {wrong_answers}")
    print(f"Core entries missing \\boxed{{}}: {missing_box}")
    print("\nCategory Distribution:")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat:<25}: {count}")
        
    if lengths:
        print(f"\nLengths: Min={min(lengths)}, Max={max(lengths)}, Avg={sum(lengths)/len(lengths):.1f}")

if __name__ == "__main__":
    main()
