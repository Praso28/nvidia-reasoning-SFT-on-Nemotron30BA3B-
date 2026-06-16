import sys
import json
from pathlib import Path
from multiprocessing import Pool

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

def process_line(line_idx_data):
    line_idx, line = line_idx_data
    if not line.strip():
        return None
    e = json.loads(line)
    pid = e['id']
    if not pid.startswith('real_') or e.get('category') != 'cryptarithm':
        return None
    
    prompt = e['prompt']
    clean_prompt = prompt
    suffix1 = '\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`'
    if prompt.endswith(suffix1):
        clean_prompt = prompt[:-len(suffix1)]
    
    gt_ans = e.get('ground_truth')
    if gt_ans is None:
        idx = e['completion'].rfind('\\boxed{')
        if idx != -1:
            gt_ans = e['completion'][idx+7:e['completion'].rfind('}')].strip()
            
    if gt_ans:
        try:
            trace = generate_crypt_trace(clean_prompt, gt_ans=gt_ans)
            if trace and ('Due to complex constraints' in trace or 'Analyzing the cryptarithm structure' in trace):
                return f'FALLBACK: {pid} | GT: {gt_ans}'
        except Exception as err:
            return f'ERROR: {pid} | {err}'
    return None

def main():
    v9_path = Path(__file__).resolve().parent / 'training/sft_dataset_v9.jsonl'
    print(f"Reading from {v9_path}...")
    with open(v9_path, 'r', encoding='utf-8') as f:
        lines = [(idx, line) for idx, line in enumerate(f)]
        
    print(f"Loaded {len(lines)} lines. Running parallel checks...")
    with Pool() as pool:
        for res in pool.imap_unordered(process_line, lines):
            if res:
                print(res, flush=True)

if __name__ == '__main__':
    main()
