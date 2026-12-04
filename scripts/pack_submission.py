#!/usr/bin/env python3
"""
Nemotron-3-Nano-30B-A3B submission.zip packager.

Packs the CONVERTED adapter into a submission.zip file ready for Kaggle.
Run AFTER convert_adapter.py.

Usage:
  python pack_submission.py --converted-dir ./output/converted --out submission.zip
"""
import argparse
import json
import zipfile
from pathlib import Path


REQUIRED_FILES = [
    "adapter_model.safetensors",
    "adapter_config.json",
]


def validate_config(config_path: Path) -> list[str]:
    """Validate adapter_config.json against known-good format."""
    errors = []
    with open(config_path) as f:
        cfg = json.load(f)

    # target_modules must be a list (not "all-linear" string)
    tgt = cfg.get("target_modules")
    if not isinstance(tgt, list):
        errors.append(f"target_modules must be a list, got: {type(tgt).__name__} = {tgt!r}")
    else:
        required = {"in_proj", "up_proj", "down_proj", "out_proj",
                    "q_proj", "k_proj", "v_proj", "o_proj", "lm_head"}
        missing  = required - set(tgt)
        if missing:
            errors.append(f"target_modules missing: {sorted(missing)}")
        # Critical: up_proj + down_proj (0.75 scored lower for missing these)
        if "up_proj" not in tgt:
            errors.append("CRITICAL: up_proj missing -> shared experts won't be adapted")
        if "down_proj" not in tgt:
            errors.append("CRITICAL: down_proj missing -> shared experts won't be adapted")
        if "in_proj" not in tgt:
            errors.append("CRITICAL: in_proj missing -> Mamba layers won't be adapted")

    # base_model_name_or_path should be null
    bm = cfg.get("base_model_name_or_path")
    if bm is not None:
        errors.append(
            f"WARNING: base_model_name_or_path = {bm!r} (should be null). "
            "0.75 used nvidia/... path and scored lower."
        )

    # rank
    if cfg.get("r") != 32:
        errors.append(f"r={cfg.get('r')} (expected 32, must match max_lora_rank=32 in vLLM)")

    return errors


def pack(converted_dir: Path, output_zip: Path) -> None:
    print("=" * 60)
    print("  Nemotron submission.zip packer")
    print(f"  Input : {converted_dir}")
    print(f"  Output: {output_zip}")
    print("=" * 60)

    # Check required files exist
    for fname in REQUIRED_FILES:
        p = converted_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    # Validate config
    print("\nValidating adapter_config.json ...")
    errors = validate_config(converted_dir / "adapter_config.json")
    for err in errors:
        prefix = "[FAIL]" if not err.startswith("WARNING") else "[WARN]"
        print(f"  {prefix} {err}")
    if any(not e.startswith("WARNING") for e in errors):
        import sys
        print("\n[FAIL] Fix errors before submitting.")
        sys.exit(1)

    # Print config summary
    with open(converted_dir / "adapter_config.json") as f:
        cfg = json.load(f)
    print(f"\n  r={cfg.get('r')}, lora_alpha={cfg.get('lora_alpha')}")
    print(f"  target_modules: {cfg.get('target_modules')}")
    print(f"  base_model: {cfg.get('base_model_name_or_path')}")
    print(f"  inference_mode: {cfg.get('inference_mode')}")

    # Print adapter size
    wt = converted_dir / "adapter_model.safetensors"
    size_mb = wt.stat().st_size / 1e6
    print(f"\n  adapter_model.safetensors: {size_mb:.0f} MB")

    # Pack zip
    print(f"\nWriting {output_zip} ...")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_STORED) as zf:
        for fname in REQUIRED_FILES:
            p = converted_dir / fname
            zf.write(p, arcname=fname)
            print(f"  + {fname} ({p.stat().st_size / 1e6:.0f} MB)")

    zip_size_mb = output_zip.stat().st_size / 1e6
    print(f"\n[OK] submission.zip created: {output_zip} ({zip_size_mb:.0f} MB)")
    print("\nUpload this zip to Kaggle as your competition submission.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-dir", required=True,
                        help="Directory from convert_adapter.py output")
    parser.add_argument("--out", default="submission.zip",
                        help="Output zip file path (default: submission.zip)")
    args = parser.parse_args()
    pack(Path(args.converted_dir), Path(args.out))


if __name__ == "__main__":
    main()
