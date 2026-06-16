import safetensors
from safetensors import safe_open
import os

path = r"F:\D_backup\Work\Nemotron\tong_adapter(0.86)\adapter_model.safetensors"

tensors = []
with safe_open(path, framework="pt", device="cpu") as f:
    for k in f.keys():
        tensor = f.get_tensor(k)
        shape = list(tensor.shape)
        dtype = tensor.dtype
        numel = tensor.numel()
        # BF16/FP16 is 2 bytes per element. Let's calculate actual bytes
        element_size = tensor.element_size()
        size_bytes = numel * element_size
        size_mb = size_bytes / (1024 * 1024)
        tensors.append({
            "name": k,
            "shape": shape,
            "dtype": str(dtype),
            "numel": numel,
            "size_bytes": size_bytes,
            "size_mb": size_mb
        })

# Sort tensors by size in descending order
tensors_sorted = sorted(tensors, key=lambda x: x["size_mb"], reverse=True)

print(f"Total number of tensors: {len(tensors)}")
print(f"Total size calculated from tensors: {sum(t['size_mb'] for t in tensors):.2f} MB")
# Print non-expert keys
print("\nNon-expert keys:")
non_expert_keys = [k for k in tensors if ".experts." not in k["name"]]
for i, t in enumerate(non_expert_keys[:50], 1):
    print(f"{i}. {t['name']} | Shape: {t['shape']}")


# Group by category
categories = {}
for t in tensors:
    # Categorize by module type
    found = False
    for cat in ["lm_head", "embed_tokens", "lora_A", "lora_B"]:
        if cat in t["name"]:
            categories[cat] = categories.get(cat, 0.0) + t["size_mb"]
            found = True
            break
    if not found:
        categories["other"] = categories.get("other", 0.0) + t["size_mb"]

print("\nSize by tensor category:")
for cat, sz in sorted(categories.items(), key=lambda x: x[1], reverse=True):
    print(f"  {cat:<15}: {sz:.2f} MB")
