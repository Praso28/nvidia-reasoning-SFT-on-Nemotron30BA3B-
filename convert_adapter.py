"""Convert Unsloth/PEFT adapter to vLLM-compatible format for Nemotron-3-Nano-30B-A3B.

Ground-truth analysis from competition submissions:
  - 0.85 LB (Tinker/huikang): target_modules = ['in_proj','k_proj','o_proj','q_proj',
      'v_proj','up_proj','down_proj','out_proj','lm_head'], base_model = null
  - 0.86 LB (tong):           target_modules = "all-linear", base_model = null (raw PEFT)
  - 0.75 LB (ours):           target_modules = ['in_proj','k_proj','o_proj','q_proj',
      'v_proj','out_proj','lm_head'], base_model = nvidia/...
      --> MISSING up_proj + down_proj (shared experts) --> why it scored 0.75!

vLLM evaluation environment (from 0.85 validation notebook):
  - vLLM v0.17.1 with V1 engine
  - NemotronHForCausalLM natively supported ("Resolved architecture: NemotronHForCausalLM")
  - "MoE model detected. Using fused MoE LoRA implementation."
  - max_lora_rank = 32, max_model_len = 8192, max_tokens = 7680

Required conversions (to go from raw Unsloth output to vLLM format):
  1. Key prefix: base_model.model.model.* -> base_model.model.backbone.*
     EXCEPTION: base_model.model.model.lm_head -> base_model.model.lm_head
  2. Strip non-LoRA tensors (base_layer.weight) - prevent lm_head weight leakage
  3. SVD merge: gate_proj.lora_A/B + x_proj.lora_A/B -> in_proj.lora_A/B (rank=32)
  4. Expert unfuse: experts.w1 -> experts.i.up_proj (for each i in 0..n_experts-1)
                    experts.w2 -> experts.i.down_proj
     Broadcast shape-[1,...] tied tensors to all experts.
  5. adapter_config.json:
     - target_modules = ['down_proj','in_proj','k_proj','lm_head','o_proj','out_proj','q_proj','up_proj','v_proj']
     - base_model_name_or_path = null (matches both 0.85 and 0.86 format)
     - inference_mode = False (matches 0.85 format - important for PEFT loading)
     - r = 32, lora_alpha = 32, lora_dropout = 0
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


# ── Target modules written to adapter_config.json (what vLLM reads) ──────────
# Verified against the 0.85 (Tinker) submission that scored 0.85 on the LB.
# CRITICAL: up_proj + down_proj MUST be present (shared experts).
# The 0.75 submission was missing these, which is why it scored lower.
VLLM_TARGET_MODULES = sorted([
    "in_proj",    # Mamba: merged from gate_proj + x_proj via SVD
    "out_proj",   # Mamba: output projection
    "q_proj",     # Attention: query
    "k_proj",     # Attention: key
    "v_proj",     # Attention: value
    "o_proj",     # Attention: output
    "up_proj",    # Shared/dense expert up-projection (REQUIRED - 0.75 missed this)
    "down_proj",  # Shared/dense expert down-projection (REQUIRED - 0.75 missed this)
    "lm_head",    # Prediction head (only LoRA delta stored, base weight stripped)
])


def _rename(key: str) -> str:
    """Remap PEFT keys to the NemotronH backbone namespace expected by vLLM."""
    # lm_head sits directly under base_model.model (NOT under backbone)
    key = key.replace("base_model.model.model.lm_head", "base_model.model.lm_head")
    # Everything else under model.model goes to model.backbone
    key = key.replace("base_model.model.model.", "base_model.model.backbone.")
    return key


def convert_adapter(adapter_dir: Path, output_dir: Path) -> None:
    print("=" * 70)
    print("  Nemotron LoRA Adapter Converter")
    print(f"  Input : {adapter_dir}")
    print(f"  Output: {output_dir}")
    print("=" * 70)

    cfg_path = adapter_dir / "adapter_config.json"
    wt_path  = adapter_dir / "adapter_model.safetensors"

    if not cfg_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found in {adapter_dir}")
    if not wt_path.exists():
        raise FileNotFoundError(f"adapter_model.safetensors not found in {adapter_dir}")

    with open(cfg_path) as f:
        config = json.load(f)

    print(f"\nTraining rank          : {config.get('r')}")
    print(f"Training lora_alpha    : {config.get('lora_alpha')}")
    print(f"Training target_modules: {config.get('target_modules')}")
    print(f"Loading weights ...")

    tensors = load_file(str(wt_path), device="cpu")
    print(f"Input tensors          : {len(tensors)}")

    output: dict[str, torch.Tensor] = {}

    # ── Step 1: Classify all tensors ──────────────────────────────────────────
    lora_bases: set[str] = set()
    skipped: list[str] = []

    for key, tensor in tensors.items():
        if key.endswith((".lora_A.weight", ".lora_B.weight")):
            base = re.sub(r"\.lora_[AB]\.weight$", "", key)
            lora_bases.add(base)
        else:
            # Non-LoRA tensor (base_layer.weight, embed_tokens, etc.) - strip it
            skipped.append(key)

    if skipped:
        print(f"\nStripped {len(skipped)} non-LoRA tensors (base weights):")
        for k in skipped[:6]:
            print(f"  STRIP: {k}")
        if len(skipped) > 6:
            print(f"  ... and {len(skipped) - 6} more")

    # ── Step 2: Find Mamba gate_proj + x_proj pairs to SVD-merge -> in_proj ──
    _mamba_map: dict[str, dict[str, str]] = {}
    for base in lora_bases:
        for proj in ("gate_proj", "x_proj"):
            if f".{proj}" in base:
                layer_path = base.rsplit(f".{proj}", 1)[0]
                _mamba_map.setdefault(layer_path, {})[proj] = base

    # Only merge layers that have BOTH gate_proj AND x_proj (MIP Mamba layers)
    mamba_merge: dict[str, dict[str, str]] = {
        lp: v for lp, v in _mamba_map.items()
        if "gate_proj" in v and "x_proj" in v
    }
    mamba_merge_bases: set[str] = {
        b for v in mamba_merge.values() for b in v.values()
    }
    print(f"\nMamba layers for SVD merge (gate+x->in_proj): {len(mamba_merge)}")

    # ── Step 3: Process standard LoRA tensors ─────────────────────────────────
    expert_groups = 0
    direct_copies = 0

    for base in sorted(lora_bases):
        lA = tensors[f"{base}.lora_A.weight"]
        lB = tensors[f"{base}.lora_B.weight"]
        rn = _rename(base)

        # Skip Mamba gate_proj/x_proj (will be SVD-merged below)
        if base in mamba_merge_bases:
            continue

        # Skip empty w3 artifacts (PEFT stores empty tensors for gate in MoE)
        if ".experts.w3" in base and lA.numel() == 0:
            continue

        # ── MoE expert unfusing: w1 -> up_proj, w2 -> down_proj ──────────────
        # PEFT stores MoE experts in batched format:
        #   w1.lora_A: [1 or n_exp, r, in_dim]  (tied or per-expert)
        #   w1.lora_B: [n_exp or 1, out_dim, r]  (per-expert or tied)
        # vLLM's fused MoE LoRA expects per-expert format: experts.i.up_proj
        if ".experts.w1" in base or ".experts.w2" in base:
            proj_name = "up_proj" if ".w1" in base else "down_proj"

            # Broadcast the tied axis (shape[0]==1) to match the other tensor
            if lA.ndim == 3 and lB.ndim == 3:
                n_exp = max(lA.shape[0], lB.shape[0])
                if lA.shape[0] == 1:
                    lA = lA.expand(n_exp, -1, -1).contiguous()
                if lB.shape[0] == 1:
                    lB = lB.expand(n_exp, -1, -1).contiguous()
            else:
                n_exp = lA.shape[0] if lA.ndim == 3 else lB.shape[0]

            for i in range(n_exp):
                exp_key = re.sub(
                    r"\.experts\.w[12]",
                    f".experts.{i}.{proj_name}",
                    rn,
                )
                output[f"{exp_key}.lora_A.weight"] = lA[i].contiguous()
                output[f"{exp_key}.lora_B.weight"] = lB[i].contiguous()
            expert_groups += 1
            continue

        # Direct copy for all other modules (attention, shared experts, lm_head)
        output[f"{rn}.lora_A.weight"] = lA
        output[f"{rn}.lora_B.weight"] = lB
        direct_copies += 1

    print(f"Direct copies          : {direct_copies} modules")
    print(f"Expert groups unfused  : {expert_groups}")

    # ── Step 4: SVD merge gate_proj + x_proj -> in_proj ──────────────────────
    print("\nSVD merge (gate_proj + x_proj -> in_proj):")
    svd_kept_pcts = []
    for layer_path, projs in sorted(mamba_merge.items()):
        rn_layer = _rename(layer_path)
        ip_base  = f"{rn_layer}.in_proj"

        gA = tensors[f"{projs['gate_proj']}.lora_A.weight"].float()  # [r, in_dim]
        gB = tensors[f"{projs['gate_proj']}.lora_B.weight"].float()  # [gate_out, r]
        xA = tensors[f"{projs['x_proj']}.lora_A.weight"].float()     # [r, in_dim]
        xB = tensors[f"{projs['x_proj']}.lora_B.weight"].float()     # [x_out, r]

        rank   = gA.shape[0]
        ip_dim = gB.shape[0] + xB.shape[0]

        # Stack into a 2*rank representation and SVD-compress back to rank
        A_cat  = torch.cat([gA, xA], dim=0)                # [2r, in_dim]
        B_blk  = torch.zeros(ip_dim, 2 * rank)
        B_blk[: gB.shape[0], :rank]  = gB
        B_blk[gB.shape[0]:,  rank:]  = xB                 # [ip_dim, 2r]

        QB, RB = torch.linalg.qr(B_blk)
        QA, RA = torch.linalg.qr(A_cat.T)
        U, S, Vh = torch.linalg.svd(RB @ RA.T, full_matrices=False)

        k     = rank
        new_B = (QB @ U[:, :k]) * S[:k].unsqueeze(0)      # [ip_dim, r]
        new_A = Vh[:k, :] @ QA.T                            # [r, in_dim]

        output[f"{ip_base}.lora_A.weight"] = new_A.to(gA.dtype)
        output[f"{ip_base}.lora_B.weight"] = new_B.to(gB.dtype)

        pct = S[:k].sum().item() / (S.sum().item() + 1e-9) * 100
        svd_kept_pcts.append(pct)

    if svd_kept_pcts:
        avg_kept = sum(svd_kept_pcts) / len(svd_kept_pcts)
        print(f"  {len(svd_kept_pcts)} layers merged | avg SVD mass kept: {avg_kept:.1f}%")

    # ── Step 5: Validation ────────────────────────────────────────────────────
    print()
    n_A = sum(1 for k in output if k.endswith(".lora_A.weight"))
    n_B = sum(1 for k in output if k.endswith(".lora_B.weight"))
    has_in_proj  = any("in_proj.lora_"   in k for k in output)
    has_out_proj = any("out_proj.lora_"  in k for k in output)
    has_up_proj  = any("up_proj.lora_"   in k for k in output)
    has_down_proj= any("down_proj.lora_" in k for k in output)
    has_lm_head  = any("lm_head.lora_"   in k for k in output)
    has_backbone = any("backbone" in k for k in output)
    has_base_w   = any(not (".lora_A." in k or ".lora_B." in k) for k in output)

    checks = [
        ("lora_A == lora_B count",     n_A == n_B,       f"{n_A} vs {n_B}"),
        ("in_proj present",             has_in_proj,      "MISSING - SVD merge failed"),
        ("out_proj present",            has_out_proj,     "MISSING"),
        ("up_proj present",             has_up_proj,      "MISSING - will score like 0.75, not 0.85+"),
        ("down_proj present",           has_down_proj,    "MISSING - will score like 0.75, not 0.85+"),
        ("lm_head present",             has_lm_head,      "MISSING"),
        ("backbone prefix present",     has_backbone,     "MISSING - key remap failed"),
        ("no raw base weights",         not has_base_w,   "BASE WEIGHTS LEAKED"),
    ]

    ok = True
    for desc, passed, fail_msg in checks:
        if passed:
            print(f"  [OK]   {desc}")
        else:
            print(f"  [FAIL] {desc}: {fail_msg}")
            ok = False

    total_mb = sum(t.numel() * t.element_size() for t in output.values()) / 1e6
    print(f"\nOutput tensors: {len(output)} (lora_A: {n_A}, lora_B: {n_B})")
    print(f"Estimated size: {total_mb:.0f} MB")

    if not ok:
        print("\n[FAIL] Validation failed - DO NOT submit this adapter.")
        sys.exit(1)

    # ── Step 6: Save ──────────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    wt_out = output_dir / "adapter_model.safetensors"
    save_file(output, str(wt_out))
    actual_mb = wt_out.stat().st_size / 1e6
    print(f"\n[OK] Saved: {wt_out} ({actual_mb:.0f} MB)")

    # ── Step 7: Write adapter_config.json ─────────────────────────────────────
    # Match the 0.85 (Tinker) submission format exactly:
    #   - target_modules: explicit list with in_proj, up_proj, down_proj, lm_head
    #   - base_model_name_or_path: null (NOT the nvidia/ path - 0.75 used nvidia/ and scored worse)
    #   - inference_mode: False (matches 0.85 - PEFT loads correctly this way)
    config["target_modules"]           = VLLM_TARGET_MODULES
    config["base_model_name_or_path"]  = None          # null - critical
    config["inference_mode"]           = False          # False - matches 0.85 format
    config["r"]                        = config.get("r", 32)
    config["lora_alpha"]               = config.get("lora_alpha", 32)
    config["lora_dropout"]             = 0              # 0 for inference
    config["bias"]                     = "none"

    cfg_out = output_dir / "adapter_config.json"
    with open(cfg_out, "w") as f:
        json.dump(config, f, indent=2)

    print(f"[OK] Config: {cfg_out}")
    print(f"     target_modules: {VLLM_TARGET_MODULES}")
    print(f"     base_model_name_or_path: null")
    print(f"     inference_mode: False")
    print(f"\n[OK] Conversion complete. Adapter is ready for vLLM submission.")
    print(f"\nTo create submission.zip:")
    print(f"  cd {output_dir} && zip submission.zip adapter_model.safetensors adapter_config.json")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Unsloth PEFT adapter to vLLM-compatible format (Nemotron-3-Nano-30B-A3B)"
    )
    parser.add_argument("--adapter-dir", required=True,
                        help="Input: raw Unsloth save directory (contains adapter_model.safetensors)")
    parser.add_argument("--output-dir",  required=True,
                        help="Output: converted submission-ready directory")
    args = parser.parse_args()
    convert_adapter(Path(args.adapter_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
