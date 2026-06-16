"""
Quick inspection of the bloated v5 adapter_model.safetensors.
Shows all tensor names/sizes sorted by size so we can see what leaked.
"""
from safetensors import safe_open
from pathlib import Path

path = Path(r"F:\D_backup\Work\Nemotron\recent_v5_adapter\submission (1)\adapter_model.safetensors")
print(f"File size on disk: {path.stat().st_size / 1e9:.3f} GB\n")

tensors = []
with safe_open(str(path), framework="pt", device="cpu") as f:
    for k in f.keys():
        tensor = f.get_tensor(k)
        size_mb = tensor.numel() * tensor.element_size() / (1024 * 1024)
        tensors.append((k, list(tensor.shape), str(tensor.dtype), size_mb))

total_mb = sum(t[3] for t in tensors)
lora_mb  = sum(t[3] for t in tensors if "lora_A" in t[0] or "lora_B" in t[0])
leak_mb  = total_mb - lora_mb

print(f"Total tensors      : {len(tensors)}")
print(f"Total size (calc)  : {total_mb:.1f} MB")
print(f"LoRA tensors size  : {lora_mb:.1f} MB")
print(f"LEAKED base weight : {leak_mb:.1f} MB\n")

# Show all NON-lora tensors (the leaks)
leaks = [(k, shape, dtype, mb) for k, shape, dtype, mb in tensors
         if "lora_A" not in k and "lora_B" not in k]
print(f"=== {len(leaks)} LEAKED (non-LoRA) tensors ===")
for k, shape, dtype, mb in sorted(leaks, key=lambda x: x[3], reverse=True):
    print(f"  {mb:8.1f} MB  {dtype}  {shape}  {k}")

print(f"\n=== LoRA tensor count: {len(tensors) - len(leaks)} ===")
