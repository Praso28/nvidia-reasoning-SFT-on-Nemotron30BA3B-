import json
import sys
import io
from pathlib import Path

# Force UTF-8 output encoding for Windows consoles
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.generation.nemotron_api import query_nemotron_ultra

def main():
    project_dir = Path(__file__).parent.resolve()
    v8_path = project_dir / "training/sft_dataset_v8.jsonl"
    
    if not v8_path.exists():
        print(f"Error: {v8_path} does not exist!")
        return
        
    print(f"Loading SFT dataset from {v8_path}...")
    with open(v8_path, "r", encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
        
    # Select one example from a few core categories
    selected_categories = ["gravity", "numeral", "equation", "cipher"]
    selected_entries = {}
    
    for entry in entries:
        pid = entry["id"]
        if not pid.startswith("real_"):
            continue
        cat = entry.get("category")
        if cat in selected_categories and cat not in selected_entries:
            selected_entries[cat] = entry
            if len(selected_entries) == len(selected_categories):
                break
                
    print(f"\nFound examples for comparison: {list(selected_entries.keys())}")
    
    for cat, entry in selected_entries.items():
        print("\n" + "=" * 80)
        print(f" CATEGORY: {cat.upper()} (ID: {entry['id']})")
        print("=" * 80)
        print("PROMPT:")
        print(entry["prompt"])
        print("-" * 50)
        
        # Local Trace
        local_comp = entry["completion"]
        local_trace = ""
        if "<think>" in local_comp and "</think>" in local_comp:
            local_trace = local_comp[local_comp.index("<think>") + 7 : local_comp.index("</think>")].strip()
        local_ans = entry.get("ground_truth", "")
        
        # Query 550B API
        print(f"Querying nvidia/nemotron-3-ultra-550b-a55b API...")
        try:
            api_res = query_nemotron_ultra(entry["prompt"])
            api_trace = api_res["reasoning"].strip()
            api_ans = api_res["content"].strip()
        except Exception as e:
            print("API query failed:", e)
            continue
            
        print("\n--- [LOCAL V8 MODEL REASONING TRACE] ---")
        print(local_trace)
        print(f"-> Local Answer: {local_ans}")
        print("\n--- [NVIDIA 550B ULTRA REASONING TRACE] ---")
        print(api_trace)
        print(f"-> Ultra Answer: {api_ans}")
        
if __name__ == "__main__":
    main()
