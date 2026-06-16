import shutil
from pathlib import Path
import subprocess

def main():
    script_dir = Path(__file__).parent.resolve()
    src_path = script_dir / "training/sft_dataset_v7.jsonl"
    dummy_path = script_dir / "training/sft_dataset_dummy.jsonl"
    
    # Read first 10 lines
    lines = []
    with open(src_path, "r", encoding="utf-8") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            lines.append(line)
            
    with open(dummy_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
        
    print(f"Created dummy SFT dataset with {len(lines)} lines at {dummy_path.resolve()}")
    
    # Run training
    cmd = [
        "project/.venv/Scripts/python",
        "project/src/training/train_lora.py",
        "--model-name", "hf-internal-testing/tiny-random-LlamaForCausalLM",
        "--dataset-path", str(dummy_path),
        "--output-dir", str(script_dir / "training/outputs_test"),
        "--epochs", "1",
        "--batch-size", "2",
        "--grad-accumulation", "1",
        "--max-length", "128"
    ]
    
    print("Running training command...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print("STDOUT:")
    print(result.stdout)
    print("STDERR:")
    print(result.stderr)
    print(f"Exit code: {result.returncode}")

if __name__ == "__main__":
    main()
