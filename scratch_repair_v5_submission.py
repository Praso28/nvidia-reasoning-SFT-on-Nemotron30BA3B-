"""
Repair v5 submission: strip per-expert LoRA tensors (11,868 of them) and
keep only the attention/projection LoRAs (96 tensors, ~52 MB).

The bloat comes from target_parameters=['mlp.experts.gate_up_proj',
'mlp.experts.down_proj'] being unrolled by Unsloth per-expert (128 experts
× ~46 MoE layers × 2 projections × 2 A/B = ~11,776 tensors, 3.4 GB).

The clean adapter keeps only backbone attention/proj + lm_head LoRAs.
"""
import shutil
import zipfile
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

SRC_DIR   = Path(r"F:\D_backup\Work\Nemotron\recent_v5_adapter\submission (1)")
DST_DIR   = Path(r"F:\D_backup\Work\Nemotron\recent_v5_adapter\submission_repaired")
ZIP_OUT   = Path(r"F:\D_backup\Work\Nemotron\recent_v5_adapter\submission_repaired.zip")

DST_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Copy adapter_config.json (needs a tiny fix too) ──────────────────────
print("Copying adapter_config.json...")
shutil.copy(SRC_DIR / "adapter_config.json", DST_DIR / "adapter_config.json")

# ── 2. Filter safetensors ────────────────────────────────────────────────────
src_st = SRC_DIR / "adapter_model.safetensors"
dst_st = DST_DIR / "adapter_model.safetensors"

print(f"Source file: {src_st.stat().st_size / 1e9:.3f} GB")
print("Filtering tensors (keeping only non-expert LoRAs)...")

kept = {}
skipped_count = 0
with safe_open(str(src_st), framework="pt", device="cpu") as f:
    all_keys = list(f.keys())
    for k in all_keys:
        if "experts" in k:
            skipped_count += 1
        else:
            kept[k] = f.get_tensor(k)

kept_mb = sum(t.numel() * t.element_size() for t in kept.values()) / 1e6
print(f"\n  Total tensors in source : {len(all_keys)}")
print(f"  Skipped (expert LoRAs)  : {skipped_count}")
print(f"  Kept                    : {len(kept)}")
print(f"  Kept size               : {kept_mb:.1f} MB")

print("\nSaving filtered adapter_model.safetensors...")
save_file(kept, dst_st)
print(f"  Saved: {dst_st.stat().st_size / 1e6:.1f} MB")

# ── 3. Package into submission.zip ───────────────────────────────────────────
print(f"\nPackaging {ZIP_OUT.name}...")
with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    zf.write(DST_DIR / "adapter_config.json",      "adapter_config.json")
    zf.write(DST_DIR / "adapter_model.safetensors", "adapter_model.safetensors")

zip_mb = ZIP_OUT.stat().st_size / 1e6
print(f"  ZIP size: {zip_mb:.1f} MB")

# ── 4. Summary ───────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("REPAIR COMPLETE")
print(f"  Repaired dir : {DST_DIR}")
print(f"  Repaired ZIP : {ZIP_OUT}  ({zip_mb:.1f} MB)")
print(f"  Tensors kept : {len(kept)}  (all attention/proj LoRAs + lm_head)")
print("="*60)

# ── 5. Sanity check: print all kept keys ────────────────────────────────────
print("\nKept tensor keys:")
for k in sorted(kept.keys()):
    t = kept[k]
    mb = t.numel() * t.element_size() / 1e6
    print(f"  {mb:6.2f} MB  {k}")
