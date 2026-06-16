import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
from src.parsers.prompt_parser import parse_prompt
from src.traces.crypt_trace_v2 import generate_crypt_trace

v9_path = Path(__file__).resolve().parent / 'training/sft_dataset_v9.jsonl'
with open(v9_path, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        e = json.loads(line)
        pid = e['id']
        if not pid.startswith('real_') or e.get('category') != 'cryptarithm':
            continue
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
            trace = generate_crypt_trace(clean_prompt, gt_ans=gt_ans)
            if trace and ('Due to complex constraints' in trace or 'Analyzing the cryptarithm structure' in trace):
                print(f'FALLBACK: {pid} | GT: {gt_ans}')
