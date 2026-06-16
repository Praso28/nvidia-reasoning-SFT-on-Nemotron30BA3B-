import os
import shutil
import json
import time
import subprocess
from pathlib import Path
from dotenv import load_dotenv

def run_command(cmd, cwd=None):
    if cmd[0] == "kaggle":
        import sys
        cmd = [sys.executable, "-m", "kaggle"] + cmd[1:]
    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(f"Command failed with exit code {result.returncode}")
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
    return result

def main():
    load_dotenv()
    
    # 1. Set environment variables for Kaggle API
    os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME", "pesola")
    token = os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY")
    if token:
        os.environ["KAGGLE_KEY"] = token
        os.environ["KAGGLE_API_TOKEN"] = token
    
    project_dir = Path(__file__).parent
    upload_dir = project_dir / "kaggle_upload"
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    print("=== STEP 1: PACKAGING ASSETS FOR KAGGLE ===")
    
    # Copy SFT dataset (93.6 MB)
    dataset_src = project_dir / "training/sft_dataset_v4.jsonl"
    if not dataset_src.exists():
        print(f"Error: dataset v4 not found at {dataset_src}")
        return
    shutil.copy(dataset_src, upload_dir / "sft_dataset_v4.jsonl")
    
    # Copy scripts
    shutil.copy(project_dir / "src/training/train_lora.py", upload_dir / "train_lora.py")
    shutil.copy(project_dir / "convert_adapter.py", upload_dir / "convert_adapter.py")
    shutil.copy(project_dir / "src/evaluation/validate_adapter.py", upload_dir / "validate_adapter.py")
    
    print("Copied files to kaggle_upload/ directory.")
    
    # 2. Write dataset-metadata.json
    metadata = {
        "title": "Nemotron SFT Assets v4",
        "id": f"{os.environ['KAGGLE_USERNAME']}/nemotron-sft-assets",
        "licenses": [{"name": "CC0-1.0"}]
    }
    with open(upload_dir / "dataset-metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
        
    print("Created dataset-metadata.json.")
    
    # 3. Create or update Kaggle Dataset
    print("\n=== STEP 2: UPLOADING DATASET TO KAGGLE ===")
    # Check if dataset exists
    check_cmd = ["kaggle", "datasets", "status", f"{os.environ['KAGGLE_USERNAME']}/nemotron-sft-assets"]
    res = run_command(check_cmd)
    
    if "Ready" in res.stdout or res.returncode == 0:
        print("Dataset exists. Uploading new version...")
        version_cmd = ["kaggle", "datasets", "version", "-p", str(upload_dir), "-m", "Update SFT assets v4"]
        run_command(version_cmd)
    else:
        print("Dataset does not exist. Creating dataset...")
        create_cmd = ["kaggle", "datasets", "create", "-p", str(upload_dir), "--dir-mode", "zip"]
        run_command(create_cmd)
        
    # 4. Use compiled competition notebook
    print("\n=== STEP 3: PREPARING PIPELINE NOTEBOOK ===")
    shutil.copy(project_dir / "competition_notebook.ipynb", project_dir / "notebook.ipynb")
    print("Copied competition_notebook.ipynb to notebook.ipynb locally.")
    
    # 5. Write kernel-metadata.json
    kernel_metadata = {
        "id": f"{os.environ['KAGGLE_USERNAME']}/nemotron-training-run",
        "title": "Nemotron Training Run",
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "false",
        "dataset_sources": [f"{os.environ['KAGGLE_USERNAME']}/nemotron-sft-assets"],
        "competition_sources": ["nvidia-nemotron-model-reasoning-challenge"],
        "kernel_sources": [],
        "model_sources": ["metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"]
    }
    with open(project_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(kernel_metadata, f, indent=2)
    print("Created kernel-metadata.json.")
    
    # 6. Push Kernel to Kaggle
    print("\n=== STEP 4: LAUNCHING KAGGLE KERNEL ===")
    push_cmd = ["kaggle", "kernels", "push", "-p", str(project_dir)]
    run_command(push_cmd)
    
    # 7. Monitor Kernel Progress
    print("\n=== STEP 5: MONITORING EXECUTION PROGRESS ===")
    status_cmd = ["kaggle", "kernels", "status", f"{os.environ['KAGGLE_USERNAME']}/nemotron-training-run"]
    
    while True:
        res = run_command(status_cmd)
        status_line = res.stdout.strip()
        print(f"[{time.strftime('%H:%M:%S')}] {status_line}")
        
        if "has status" in status_line:
            status = status_line.split("has status")[-1].strip().lower()
            if "complete" in status or "error" in status or "failed" in status:
                break
        time.sleep(60)
        
    # 8. Retrieve outputs
    if "complete" in status:
        print("\n=== STEP 6: DOWNLOADING FINAL ARTIFACTS ===")
        output_cmd = ["kaggle", "kernels", "output", f"{os.environ['KAGGLE_USERNAME']}/nemotron-training-run", "-p", str(project_dir / "kaggle_outputs")]
        run_command(output_cmd)
        print("Outputs downloaded to project/kaggle_outputs/")
    else:
        print("\nExecution did not complete successfully.")

if __name__ == "__main__":
    main()
