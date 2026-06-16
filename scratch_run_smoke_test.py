import shutil
import sys
import subprocess
from pathlib import Path

def main():
    print("=== STARTING NEMOTRON PIPELINE SMOKE TEST ===")
    
    project_dir = Path(__file__).parent.resolve()
    dataset_path = project_dir / "training/sft_dataset_v8.jsonl"

    smoke_dataset_path = project_dir / "training/sft_dataset_smoke.jsonl"
    output_dir = project_dir / "training/outputs_smoke"
    
    # 1. Create a tiny 10-sample SFT dataset for testing
    if not dataset_path.exists():
        print(f"Error: Base SFT dataset not found at {dataset_path}")
        sys.exit(1)
        
    print(f"Reading base SFT dataset from {dataset_path}...")
    lines = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            lines.append(line)
            
    with open(smoke_dataset_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Created smoke dataset with {len(lines)} examples at {smoke_dataset_path}")
    
    # 2. Run tiny model training
    train_cmd = [
        sys.executable,
        "src/training/train_lora.py",
        "--model-name", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "--dataset-path", str(smoke_dataset_path),
        "--output-dir", str(output_dir),
        "--epochs", "1",
        "--batch-size", "1",
        "--grad-accumulation", "1",
        "--max-length", "128",
        "--tiny"
    ]
    
    print("\n--- Running train_lora.py in tiny configuration ---")
    print(f"Command: {' '.join(train_cmd)}")
    result = subprocess.run(train_cmd, capture_output=True, text=True, encoding="utf-8")
    print("STDOUT:")
    print(result.stdout)
    print("STDERR:")
    print(result.stderr)
    
    if result.returncode != 0:
        print("FAIL: train_lora.py failed")
        sys.exit(1)
        
    adapter_dir = output_dir / "final_adapter"
    if not adapter_dir.exists():
        print(f"FAIL: Adapter output directory {adapter_dir} was not created")
        sys.exit(1)
        
    # 3. Convert adapter
    converted_dir = output_dir / "converted_adapter"
    convert_cmd = [
        sys.executable,
        "convert_adapter.py",
        "--adapter-dir", str(adapter_dir),
        "--output-dir", str(converted_dir)
    ]
    
    print("\n--- Running convert_adapter.py ---")
    print(f"Command: {' '.join(convert_cmd)}")
    result = subprocess.run(convert_cmd, capture_output=True, text=True, encoding="utf-8")
    print("STDOUT:")
    print(result.stdout)
    print("STDERR:")
    print(result.stderr)
    
    if result.returncode != 0:
        print("FAIL: convert_adapter.py failed")
        sys.exit(1)
        
    # 4. Validate adapter
    validate_cmd = [
        sys.executable,
        "src/evaluation/validate_adapter.py",
        "--adapter-dir", str(converted_dir),
        "--smoke-test"
    ]

    
    print("\n--- Running validate_adapter.py ---")
    print(f"Command: {' '.join(validate_cmd)}")
    result = subprocess.run(validate_cmd, capture_output=True, text=True, encoding="utf-8")
    print("STDOUT:")
    print(result.stdout)
    print("STDERR:")
    print(result.stderr)
    
    if result.returncode != 0:
        print("FAIL: validate_adapter.py failed")
        sys.exit(1)
        
    print("\n=== SMOKE TEST VERDICT: PASS ===")

if __name__ == "__main__":
    main()
