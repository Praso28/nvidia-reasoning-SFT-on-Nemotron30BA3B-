import shutil
from pathlib import Path
from safetensors.torch import load_file, save_file
import subprocess
import sys

src_dir = Path(r"F:\D_backup\Work\Nemotron\submission(0.75)")
dst_dir = Path(r"F:\D_backup\Work\Nemotron\repaired_submission")
dst_dir.mkdir(parents=True, exist_ok=True)

# 1. Copy config
print("Copying adapter_config.json...")
shutil.copy(src_dir / "adapter_config.json", dst_dir / "adapter_config.json")

# 2. Load tensors, drop the base layer weights, and save
print("Loading safetensors...")
tensors = load_file(src_dir / "adapter_model.safetensors", device="cpu")
print(f"Original tensor count: {len(tensors)}")

target_key = "base_model.model.lm_head.base_layer.weight"
if target_key in tensors:
    print(f"Removing '{target_key}'...")
    del tensors[target_key]
else:
    print(f"Warning: '{target_key}' not found in tensors!")

print(f"New tensor count: {len(tensors)}")
print("Saving repaired safetensors...")
save_file(tensors, dst_dir / "adapter_model.safetensors")

# 3. Run validation
print("\nRunning static validation on repaired adapter...")
val_script = Path("project/src/evaluation/validate_adapter.py")
run_args = [sys.executable, str(val_script), "--adapter-dir", str(dst_dir)]
result = subprocess.run(run_args, capture_output=True, text=True)
print("STDOUT:")
print(result.stdout)
print("STDERR:")
print(result.stderr)

if result.returncode == 0:
    print("SUCCESS: Repaired adapter validated successfully!")
else:
    print("FAILURE: Validation failed.")
