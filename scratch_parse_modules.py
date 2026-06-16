import re
from collections import Counter

def main():
    modules = []
    with open("nemotron_modules.txt", "r", encoding="utf-8") as f:
        for line in f:
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) == 2:
                    name, cls_name = parts
                    modules.append((name, cls_name))

    print(f"Total modules: {len(modules)}")
    
    # Let's count by class name
    cls_counts = Counter(cls for _, cls in modules)
    print("\nModule counts by class name:")
    for cls, count in sorted(cls_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:<30} | {count}")

    # Let's count specific modules
    print("\n--- Model Architecture Summary ---")
    layers = set()
    mamba_layers = set()
    moe_layers = set()
    
    linear_modules = []
    mamba_modules = []
    moe_modules = []
    
    for name, cls in modules:
        # Extract layer index if any
        match = re.match(r"^backbone\.layers\.(\d+)", name)
        if match:
            layer_idx = int(match.group(1))
            layers.add(layer_idx)
            if ".mixer" in name:
                # Mixer is either Mamba or MoE
                if "Mamba" in cls or "Mamba" in name or ".layers.0.mixer" in name or layer_idx % 2 == 0:
                    mamba_layers.add(layer_idx)
                else:
                    moe_layers.add(layer_idx)

        # Check if it's a leaf Linear module (contains no submodules that are also printed, 
        # or we check if it is of type 'Linear')
        if cls == "Linear":
            linear_modules.append(name)
            
        if "Mamba" in cls or "Mamba" in name or (match and int(match.group(1)) % 2 == 0):
            mamba_modules.append((name, cls))
        elif "MOE" in cls or "expert" in name or (match and int(match.group(1)) % 2 == 1):
            moe_modules.append((name, cls))

    print(f"Total layers: {len(layers)}")
    print(f"Mamba layers ({len(mamba_layers)}): {sorted(list(mamba_layers))}")
    print(f"MoE layers ({len(moe_layers)}): {sorted(list(moe_layers))}")
    print(f"Total Linear modules: {len(linear_modules)}")

    # Group linear modules by type
    linear_groups = Counter()
    for name in linear_modules:
        if "shared_experts" in name:
            linear_groups["MoE Shared Expert (up_proj/down_proj)"] += 1
        elif "experts" in name:
            linear_groups["MoE Expert (up_proj/down_proj)"] += 1
        elif "mixer.in_proj" in name:
            linear_groups["Mamba in_proj"] += 1
        elif "mixer.out_proj" in name:
            linear_groups["Mamba out_proj"] += 1
        elif "lm_head" in name:
            linear_groups["lm_head"] += 1
        else:
            linear_groups["Other Linear"] += 1

    print("\nLinear module breakdown:")
    for group, count in sorted(linear_groups.items(), key=lambda x: x[1], reverse=True):
        print(f"  {group:<50} | {count}")

    # Display some example names of each linear type
    print("\nExamples of Linear Modules:")
    for group_pattern in ["mixer.in_proj", "mixer.out_proj", "experts.*up_proj", "experts.*down_proj", "shared_experts", "lm_head"]:
        pattern = group_pattern.replace("*", ".*")
        matches = [name for name in linear_modules if re.search(pattern, name)]
        if matches:
            print(f"  Pattern: {group_pattern} -> {matches[0]} (and {len(matches)-1} others)")

if __name__ == "__main__":
    main()
