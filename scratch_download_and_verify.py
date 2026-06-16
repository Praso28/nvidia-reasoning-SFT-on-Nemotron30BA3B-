import shutil
import os
from pathlib import Path
import kagglehub
from safetensors.torch import load_file

def main():
    cache_dir = Path("C:/Users/prana/.cache/kagglehub/models/huikang/nemotron-adapter/transformers/default/20")
    if cache_dir.exists():
        print(f"Deleting corrupt cache at {cache_dir}...")
        shutil.rmtree(cache_dir)
        
    print("Downloading model from Kaggle...")
    download_path = kagglehub.model_download("huikang/nemotron-adapter/transformers/default/20")
    print(f"Downloaded to: {download_path}")
    
    weights_path = Path(download_path) / "adapter_model.safetensors"
    print(f"Verifying weights file size: {weights_path.stat().st_size} bytes")
    
    try:
        tensors = load_file(weights_path, device="cpu")
        print(f"Successfully loaded {len(tensors)} tensors!")
        print("First 10 keys:")
        for k in sorted(tensors.keys())[:10]:
            print(f"  {k}")
    except Exception as e:
        print(f"Failed to load weights: {e}")

if __name__ == "__main__":
    main()
