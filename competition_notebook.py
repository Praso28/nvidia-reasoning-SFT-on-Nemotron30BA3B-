"""
Generates competition_notebook.ipynb — a self-contained Kaggle notebook
designed to run on the RTX 6000 Pro inside the NVIDIA Nemotron competition.

Constraints:
  - No internet access
  - All model files mounted locally at /kaggle/input/
  - SFT dataset attached from pesola/nemotron-sft-assets
  - All training/conversion/validation logic embedded inline (no pip install, no external scripts)
"""

import json
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────
def to_source(raw: str) -> list[str]:
    """Convert a raw multi-line string into Jupyter source format.
    Each line ends with '\\n' except the last one.
    """
    lines = raw.split("\n")
    # strip leading blank line if present (from triple-quote indentation)
    if lines and lines[0].strip() == "":
        lines = lines[1:]
    # strip trailing blank lines
    while lines and lines[-1].strip() == "":
        lines.pop()
    result = []
    for i, ln in enumerate(lines):
        result.append(ln + "\n" if i < len(lines) - 1 else ln)
    return result


def cell(raw_source: str, cell_type: str = "code") -> dict:
    source = to_source(raw_source) if isinstance(raw_source, str) else raw_source
    base = {"cell_type": cell_type, "metadata": {}, "source": source}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def md(raw_source: str) -> dict:
    return cell(raw_source, "markdown")


def code(raw_source: str) -> dict:
    return cell(raw_source, "code")


# ── Cell sources (each line is a string) ─────────────────────────────────────

CELL_PHASE0 = r"""# ═══════════════════════════════════════════════
# PHASE 0 — Environment Verification
# ═══════════════════════════════════════════════
import os, sys, shutil, glob, json, re, types, zipfile
from pathlib import Path
import torch

print("=== PHASE 0: ENVIRONMENT VERIFICATION ===")
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")

# Set PyTorch allocator configuration to prevent memory fragmentation
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
print("PyTorch allocator configured with expandable_segments:True")

# ── Clean up working directory ────────────────────────────────────────────────
print("\n--- Cleaning up working directory ---")
working_dir = Path("/kaggle/working")
for p in working_dir.glob("*"):
    if p.name != ".virtual_documents":
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            print(f"  Deleted old file/dir: {p.name}")
        except Exception as e:
            print(f"  Could not delete {p.name}: {e}")

cuda_ok = torch.cuda.is_available()
print(f"CUDA Available: {cuda_ok}")
if cuda_ok:
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    bf16 = torch.cuda.is_bf16_supported()
    print(f"  Device:   {dev}")
    print(f"  Compute:  sm_{cap[0]}{cap[1]}")
    print(f"  BF16:     {bf16}")
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  VRAM:     {mem_gb:.1f} GB")

total, used, free = shutil.disk_usage("/")
print(f"Disk: {total/1e9:.0f} GB total, {free/1e9:.0f} GB free")

# ── Locate model ──────────────────────────────────────────────────────────────
print("\n--- Scanning /kaggle/input/ for model ---")
model_path = None
for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
    p = Path(cfg).parent
    if (p / "tokenizer_config.json").exists():
        model_path = p
        print(f"Found model at: {model_path}")
        break

if model_path is None:
    # Fallback: look for any directory with .safetensors
    for sf in glob.glob("/kaggle/input/**/*.safetensors", recursive=True):
        model_path = Path(sf).parent
        print(f"Found weights at: {model_path}")
        break

if model_path is None:
    print("WARNING: Model not found. List /kaggle/input/:")
    for p in sorted(Path("/kaggle/input").rglob("*"))[:80]:
        print(" ", p)
else:
    print(f"Model path confirmed: {model_path}")

# ── Locate SFT dataset ────────────────────────────────────────────────────────
dataset_path = None
for candidate in [
    "/kaggle/input/datasets/pesola/sft-data/sft_dataset_v5.jsonl",
    "/kaggle/input/sft-data/sft_dataset_v5.jsonl",
    "/kaggle/input/nemotron-sft-assets/sft_dataset_v5.jsonl",
    "/kaggle/input/datasets/pesola/sft-data/sft_dataset_v4.jsonl",
    "/kaggle/input/sft-data/sft_dataset_v4.jsonl",
    "/kaggle/input/nemotron-sft-assets/sft_dataset_v4.jsonl",
]:
    if Path(candidate).exists():
        dataset_path = Path(candidate)
        break

if dataset_path is None:
    # Search broadly
    hits = glob.glob("/kaggle/input/**/sft_dataset_v5.jsonl", recursive=True)
    if not hits:
        hits = glob.glob("/kaggle/input/**/sft_dataset_v4.jsonl", recursive=True)
    if hits:
        dataset_path = Path(hits[0])

if dataset_path:
    size_mb = dataset_path.stat().st_size / 1e6
    print(f"Dataset:    {dataset_path}  ({size_mb:.1f} MB)")
else:
    print("ERROR: sft_dataset_v5.jsonl or sft_dataset_v4.jsonl not found!")
    print("Available inputs:")
    for p in sorted(Path("/kaggle/input").rglob("*.jsonl"))[:20]:
        print(" ", p)
"""

CELL_PHASE1 = r"""# ═══════════════════════════════════════════════
# PHASE 1 — Package Verification & Offline Installation
# ═══════════════════════════════════════════════
print("=== PHASE 1: PACKAGE VERIFICATION & OFFLINE INSTALLATION ===")
import importlib
import subprocess
import sys
from pathlib import Path

# Scan for setup.py files under /kaggle/input (since Kaggle auto-extracts tarballs)
print("Scanning /kaggle/input for package source directories...")
setup_files = []
try:
    setup_files = list(Path("/kaggle/input").rglob("setup.py"))
    print(f"All found setup.py paths: {setup_files}")
except Exception as e:
    print(f"Error scanning directory: {e}")

causal_dir = None
mamba_dir = None
for sf in setup_files:
    parent = sf.parent
    name_lower = parent.name.lower()
    if "causal_conv1d" in name_lower or "causal-conv1d" in name_lower:
        causal_dir = parent
    elif "mamba_ssm" in name_lower or "mamba-ssm" in name_lower or "mamba" in name_lower:
        mamba_dir = parent

if causal_dir:
    import shutil
    temp_causal = Path("/tmp/causal_conv1d")
    if temp_causal.exists():
        shutil.rmtree(temp_causal)
    print(f"Copying causal-conv1d to writable path: {temp_causal}...")
    shutil.copytree(causal_dir, temp_causal)

    print(f"\nInstalling causal-conv1d offline from directory: {temp_causal} (compiling using nvcc)...")
    try:
        import os
        env = os.environ.copy()
        env["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
        env["MAMBA_FORCE_BUILD"] = "TRUE"
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-v", "--no-index", "--no-deps", "--no-build-isolation", str(temp_causal)],
            capture_output=True, text=True, check=True, env=env
        )
        print("STDOUT:")
        print(res.stdout)
        print("Successfully installed causal-conv1d.")
    except subprocess.CalledProcessError as e:
        print("Failed to install causal-conv1d!")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)
        raise e
else:
    print("\nWARNING: causal-conv1d source directory not found under /kaggle/input")

if mamba_dir:
    import shutil
    temp_mamba = Path("/tmp/mamba_ssm")
    if temp_mamba.exists():
        shutil.rmtree(temp_mamba)
    print(f"Copying mamba-ssm to writable path: {temp_mamba}...")
    shutil.copytree(mamba_dir, temp_mamba)

    print(f"\nInstalling mamba-ssm offline from directory: {temp_mamba} (compiling using nvcc)...")
    try:
        import os
        env = os.environ.copy()
        env["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
        env["MAMBA_FORCE_BUILD"] = "TRUE"
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-v", "--no-index", "--no-deps", "--no-build-isolation", str(temp_mamba)],
            capture_output=True, text=True, check=True, env=env
        )
        print("STDOUT:")
        print(res.stdout)
        print("Successfully installed mamba-ssm.")
    except subprocess.CalledProcessError as e:
        print("Failed to install mamba-ssm!")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)
        raise e
else:
    print("\nWARNING: mamba-ssm source directory not found under /kaggle/input")

required = {
    "transformers": "transformers",
    "peft":         "peft",
    "safetensors":  "safetensors",
    "accelerate":   "accelerate",
    "causal_conv1d": "causal_conv1d",
    "mamba_ssm":    "mamba_ssm",
}

print("\nVerifying package imports...")
ok = True
for pkg, imp in required.items():
    try:
        mod = importlib.import_module(imp)
        ver = getattr(mod, "__version__", "?")
        print(f"  [OK] {pkg}=={ver}")
    except ImportError:
        print(f"  [MISSING] {pkg}")
        ok = False

if not ok:
    raise RuntimeError("Required packages missing. Check compilation logs above.")
print("All packages present and verified.")
"""

CELL_PHASE2_TRAIN = r"""# ═══════════════════════════════════════════════
# PHASE 2 — LoRA Training (embedded, no-internet)
# ═══════════════════════════════════════════════
print("=== PHASE 2: LORA TRAINING ===")
assert model_path is not None, "model_path is None — check PHASE 0"
assert dataset_path is not None, "dataset_path is None — check PHASE 0"

# ── Mamba dependency mocks (mamba_ssm not available in Kaggle container) ───────
import sys, importlib.util, types
from importlib.machinery import ModuleSpec
from unittest.mock import MagicMock

try:
    import mamba_ssm
    print("mamba_ssm found natively.")
except ImportError:
    _mock_names = [
        "mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton",
        "mamba_ssm.ops.triton.layernorm_gated",
        "mamba_ssm.ops.triton.selective_state_update",
        "mamba_ssm.modules", "mamba_ssm.modules.mamba_simple",
        "mamba_ssm.modules.mamba2_simple",
        "mamba_ssm.ops.triton.ssd_combined",
        "causal_conv1d", "causal_conv1d.causal_conv1d_fn",
    ]
    for _name in _mock_names:
        _m = MagicMock()
        _m.__spec__ = ModuleSpec(_name, None)
        sys.modules[_name] = _m

    _orig_find = importlib.util.find_spec
    def _find_spec(name, package=None):
        if name in _mock_names or any(name.startswith(m + ".") for m in _mock_names):
            return ModuleSpec(name, None)
        try:
            return _orig_find(name, package)
        except Exception:
            return None
    importlib.util.find_spec = _find_spec

    # Define PyTorch fallback rmsnorm_fn
    def rmsnorm_fn_pytorch(x, weight, bias=None, z=None, eps=1e-6, group_size=None, norm_before_gate=False):
        import torch
        import torch.nn.functional as F
        input_dtype = x.dtype
        x = x.to(torch.float32)
        if z is not None:
            z = z.to(torch.float32)
            
        if z is not None and not norm_before_gate:
            x = x * F.silu(z)
            
        if group_size is not None:
            shape = x.shape
            x = x.view(*shape[:-1], shape[-1] // group_size, group_size)
            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + eps)
            x = x.view(*shape)
        else:
            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + eps)
            
        if z is not None and norm_before_gate:
            x = x * F.silu(z)
            
        x = x * weight.to(torch.float32)
        if bias is not None:
            x = x + bias.to(torch.float32)
            
        return x.to(input_dtype)

    # Inject mock rmsnorm_fn
    layernorm_gated = types.ModuleType("mamba_ssm.ops.triton.layernorm_gated")
    layernorm_gated.rmsnorm_fn = rmsnorm_fn_pytorch
    sys.modules["mamba_ssm.ops.triton.layernorm_gated"] = layernorm_gated

    try:
        import transformers.utils.import_utils as _iu
        _iu.is_mamba_2_ssm_available = lambda: False
        _iu.is_causal_conv1d_available = lambda: False
    except Exception:
        pass
    print("mamba_ssm mocked with PyTorch fallback active.")

# ── Imports ────────────────────────────────────────────────────────────────────
import json
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments, DataCollatorForSeq2Seq,
)
from peft import get_peft_model, LoraConfig, TaskType


# ── Dataset ────────────────────────────────────────────────────────────────────
class SFTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=8192):
        self.entries = []
        
        PROMPT_SUFFIX = (
            "\nPlease put your final answer inside `\\boxed{}`. "
            "For example: `\\boxed{your answer}`"
        )
        
        # Ensure tokenizer has chat template set
        if tokenizer.chat_template is None:
            NEMOTRON_CHAT_TEMPLATE = (
                "{% for message in messages %}"
                "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
                "{% endfor %}"
                "{% if add_generation_prompt %}"
                "{{ '<|im_start|>assistant\\n' }}"
                "{% if enable_thinking %}"
                "{{ '<think>\\n' }}"
                "{% endif %}"
                "{% endif %}"
            )
            tokenizer.chat_template = NEMOTRON_CHAT_TEMPLATE
        
        with open(data_path, "r", encoding="utf-8") as f:
            raw_entries = [json.loads(line) for line in f if line.strip()]
        
        print(f"Pre-tokenizing {len(raw_entries)} training examples...")
        for e in raw_entries:
            # 1. Process prompt using apply_chat_template
            messages = [{"role": "user", "content": e["prompt"] + PROMPT_SUFFIX}]
            res_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            if isinstance(res_prompt, dict):
                prompt_ids = res_prompt["input_ids"]
            elif hasattr(res_prompt, "input_ids"):
                prompt_ids = res_prompt.input_ids
            else:
                prompt_ids = res_prompt
            prompt_ids = list(prompt_ids)

            # 2. Process completion by stripping <think>\n and appending <|im_end|>
            completion = e["completion"]
            if completion.startswith("<think>\n"):
                completion = completion[len("<think>\n"):]
            elif completion.startswith("<think>"):
                completion = completion[len("<think>"):]

            if not completion.endswith("<|im_end|>"):
                completion = completion + "<|im_end|>"

            res_completion = tokenizer.encode(completion, add_special_tokens=False)
            if isinstance(res_completion, dict):
                completion_ids = res_completion["input_ids"]
            elif hasattr(res_completion, "input_ids"):
                completion_ids = res_completion.input_ids
            else:
                completion_ids = res_completion
            completion_ids = list(completion_ids)

            # 3. Combine
            input_ids = prompt_ids + completion_ids
            labels    = [-100] * len(prompt_ids) + completion_ids
            
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                labels    = labels[:max_length]
                
            self.entries.append({
                "input_ids":      input_ids,
                "labels":         labels,
                "attention_mask": [1]*len(input_ids),
            })
        print(f"Loaded {len(self.entries)} pre-tokenized examples.")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        return self.entries[idx]

# ── TF32 settings for Hopper/Ampere (H200/A100) speedup ───────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print("TF32 enabled for faster matrix multiplication.")

# ── Load tokenizer & model ─────────────────────────────────────────────────────
print(f"Loading tokenizer from {model_path} ...")
tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Try using FlashAttention-2 if installed, fallback to eager since sdpa is unsupported by NemotronH
attn_impl = "eager"
try:
    import flash_attn
    attn_impl = "flash_attention_2"
    print("Using FlashAttention-2 for high performance.")
except ImportError:
    print("FlashAttention-2 not found. Defaulting to eager attention.")

print(f"Loading model from {model_path} ...")
model = AutoModelForCausalLM.from_pretrained(
    str(model_path),
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    trust_remote_code=True,
    local_files_only=True,
    attn_implementation=attn_impl,
)
print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Fix variance_epsilon & override Mamba chunk_size for PyTorch VRAM optimization ──
for name, module in model.named_modules():
    if hasattr(module, 'variance_epsilon') and not isinstance(module.variance_epsilon, (int, float)):
        module.variance_epsilon = 1e-6
    if type(module).__name__ == "NemotronHMamba2Mixer":
        module.chunk_size = 128
print("Variance epsilon fixed and Mamba mixer chunk_size overridden to 128.")

# ── Warm-start from Tong 0.86 adapter ──────────────────────────────────────────
adapter_path = None
for cfg in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True):
    p = Path(cfg).parent
    # Check that it's a PEFT adapter directory (has safetensors and config)
    if (p / "adapter_model.safetensors").exists():
        # Exclude our own output directory if we are running in the same space
        if "outputs_v1" not in str(p):
            adapter_path = p
            print(f"Found warm-start adapter candidate at: {adapter_path}")
            break

if adapter_path:
    import tempfile
    from safetensors.torch import load_file as _lf, save_file as _sf
    from peft import PeftModel
    
    # Create a temporary directory to store the corrected adapter
    temp_adapter_dir = Path(tempfile.gettempdir()) / "corrected_adapter"
    if temp_adapter_dir.exists():
        shutil.rmtree(temp_adapter_dir)
    temp_adapter_dir.mkdir(parents=True, exist_ok=True)
    
    # Load, convert, and save weights and config
    import json, re, torch
    
    weights = _lf(adapter_path / "adapter_model.safetensors", device="cpu")
    corrected_weights = {}
    
    def rename_key(key_name: str) -> str:
        if "base_model.model.model.lm_head" in key_name:
            return key_name.replace("base_model.model.model.lm_head", "base_model.model.lm_head")
        return key_name.replace("base_model.model.model", "base_model.model.backbone")

    base_names = set()
    for key in weights:
        if not key.endswith((".lora_A.weight", ".lora_B.weight")):
            corrected_weights[rename_key(key)] = weights[key]
            continue
        base_names.add(re.sub(r"\.lora_[AB]\.weight$", "", key))

    # Find Mamba gate_proj + x_proj pairs to merge -> in_proj
    mamba_layers = {}
    for base in base_names:
        for proj in ("gate_proj", "x_proj"):
            if f".{proj}" in base:
                lp = base.rsplit(f".{proj}", 1)[0]
                mamba_layers.setdefault(lp, {})[proj] = base

    mamba_merge = {lp: v for lp, v in mamba_layers.items() if len(v) == 2}
    merge_bases  = {b for v in mamba_merge.values() for b in v.values()}

    for base in sorted(base_names):
        if base in merge_bases:
            continue
        lA = weights[f"{base}.lora_A.weight"]
        lB = weights[f"{base}.lora_B.weight"]
        rn = rename_key(base)

        if ".experts.w3" in base and lA.numel() == 0:
            continue

        if ".experts.w1" in base or ".experts.w2" in base:
            if lA.shape[0] == 1: lA = lA.expand(lB.shape[0], -1, -1).contiguous()
            if lB.shape[0] == 1: lB = lB.expand(lA.shape[0], -1, -1).contiguous()
            n_exp = lA.shape[0]
            pn = "up_proj" if ".w1" in base else "down_proj"
            for i in range(n_exp):
                exp_rn = re.sub(r"\.experts\.w[12]", f".experts.{i}.{pn}", rn)
                corrected_weights[f"{exp_rn}.lora_A.weight"] = lA[i].contiguous()
                corrected_weights[f"{exp_rn}.lora_B.weight"] = lB[i].contiguous()
            continue

        corrected_weights[f"{rn}.lora_A.weight"] = lA
        corrected_weights[f"{rn}.lora_B.weight"] = lB

    for lp, projs in sorted(mamba_merge.items()):
        rn_lp   = rename_key(lp)
        ip_base = f"{rn_lp}.in_proj"
        gA = weights[f"{projs['gate_proj']}.lora_A.weight"].float()
        gB = weights[f"{projs['gate_proj']}.lora_B.weight"].float()
        xA = weights[f"{projs['x_proj']}.lora_A.weight"].float()
        xB = weights[f"{projs['x_proj']}.lora_B.weight"].float()
        
        rank    = gA.shape[0]
        ip_dim  = gB.shape[0] + xB.shape[0]
        
        A_cat   = torch.cat([gA, xA], dim=0)
        B_blk   = torch.zeros(ip_dim, 2 * rank)
        B_blk[:gB.shape[0], :rank]   = gB
        B_blk[gB.shape[0]:, rank:]   = xB
        
        QB, RB  = torch.linalg.qr(B_blk)
        QA, RA  = torch.linalg.qr(A_cat.T)
        U, S, Vh = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        k       = rank
        new_B   = (QB @ U[:, :k]) * S[:k].unsqueeze(0)
        new_A   = Vh[:k, :] @ QA.T
        
        expected_out_features = 10304
        try:
            module_path = rename_key(lp).replace("base_model.model.", "")
            in_proj_module = model.get_submodule(f"{module_path}.in_proj")
            expected_out_features = in_proj_module.out_features
        except Exception:
            pass
            
        if expected_out_features > new_B.shape[0]:
            padded_B = torch.zeros(expected_out_features, new_B.shape[1], dtype=new_B.dtype, device=new_B.device)
            padded_B[:new_B.shape[0], :] = new_B
            new_B = padded_B
            
        corrected_weights[f"{ip_base}.lora_A.weight"] = new_A.to(gA.dtype)
        corrected_weights[f"{ip_base}.lora_B.weight"] = new_B.to(gB.dtype)
        print(f"  SVD {lp}: kept {S[:k].sum():.2f}/{S.sum():.2f} ({S[:k].sum()/S.sum()*100:.1f}%)")

    _sf(corrected_weights, temp_adapter_dir / "adapter_model.safetensors")
    
    # Save aligned config to the temp directory
    with open(adapter_path / "adapter_config.json") as f:
        config = json.load(f)
    config["target_modules"] = "all-linear"
    config["base_model_name_or_path"] = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    with open(temp_adapter_dir / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2)
        
    print(f"Corrected adapter weights and config saved to {temp_adapter_dir}")
    
    print(f"Merging warm-start adapter weights from {temp_adapter_dir}...")
    model = PeftModel.from_pretrained(model, str(temp_adapter_dir))
    model = model.merge_and_unload()
    print("✅ Warm-started from 0.86 adapter.")
    
    # Clean up temp corrected adapter directory to free up space
    try:
        shutil.rmtree(temp_adapter_dir)
        print("Cleaned up temporary corrected adapter directory.")
    except Exception as e:
        print(f"Warning cleaning up temp adapter: {e}")
else:
    print("⚠️ 0.86 adapter not found — training from base model.")

# ── LoRA config ────────────────────────────────────────────────────────────────
TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj",
                  "in_proj", "out_proj"]

model.gradient_checkpointing_enable()

peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=TARGET_MODULES,
    bias="none",
)
model = get_peft_model(model, peft_config)

# ── Replace parameters/buffers on the meta device with zeros on GPU device ──
dev = "cuda" if torch.cuda.is_available() else "cpu"
for name, module in model.named_modules():
    for attr_name, param in list(module._parameters.items()):
        if param is not None and param.device.type == "meta":
            new_param = torch.nn.Parameter(torch.zeros_like(param, device=dev))
            module._parameters[attr_name] = new_param
    for attr_name, buf in list(module._buffers.items()):
        if buf is not None and buf.device.type == "meta":
            new_buf = torch.zeros_like(buf, device=dev)
            module._buffers[attr_name] = new_buf
print(f"Meta device parameters replaced on {dev}.")

model.print_trainable_parameters()


# Count attached modules
attached = [k for k, _ in model.named_parameters() if "lora_" in k]
in_proj_ok  = any("in_proj.lora_"  in k for k in attached)
out_proj_ok = any("out_proj.lora_" in k for k in attached)
print(f"in_proj attached:  {in_proj_ok}")
print(f"out_proj attached: {out_proj_ok}")

# ── Dataset ────────────────────────────────────────────────────────────────────
MAX_LENGTH = 8192
EPOCHS     = 1
LR         = 5e-5
OUTPUT_DIR = Path("/kaggle/working/outputs_v1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Hardware auto-scaling: maximize batch size and workers based on available VRAM
BATCH_SIZE = 1
GRAD_ACCUM = 64
NUM_WORKERS = 0
pin_mem = False

if torch.cuda.is_available():
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"Detected GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM: {total_mem_gb:.1f} GB")
    
    if total_mem_gb > 90:  # Blackwell RTX 6000 / H100 / H200 (96GB+)
        BATCH_SIZE = 2
        GRAD_ACCUM = 32
        NUM_WORKERS = 0
        pin_mem = True
        print(f"Optimizing parameters for high-VRAM GPU (e.g. Blackwell / H200 / H100). Batch size: {BATCH_SIZE}, accumulation: {GRAD_ACCUM}.")
    elif total_mem_gb > 70:  # A100 (80GB)
        BATCH_SIZE = 1
        GRAD_ACCUM = 64
        NUM_WORKERS = 0
        pin_mem = True
        print(f"Optimizing parameters for mid-VRAM GPU (e.g. A100-80G). Batch size: {BATCH_SIZE}, accumulation: {GRAD_ACCUM}.")
    else:
        print(f"Using standard low-VRAM baseline parameters. Batch size: {BATCH_SIZE}, accumulation: {GRAD_ACCUM}.")

full_dataset = SFTDataset(dataset_path, tokenizer, max_length=MAX_LENGTH)
train_size   = int(0.95 * len(full_dataset))
val_size     = len(full_dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
print(f"Train: {len(train_dataset)}  |  Val: {len(val_dataset)}")

# ── Training ────────────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = str(OUTPUT_DIR),
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    gradient_accumulation_steps = GRAD_ACCUM,
    learning_rate               = LR,
    num_train_epochs            = EPOCHS,
    logging_steps               = 10,
    eval_strategy               = "steps",
    eval_steps                  = 100,
    save_strategy               = "steps",
    save_steps                  = 200,
    save_total_limit            = 2,
    fp16=False, bf16=True,
    gradient_checkpointing      = True,
    lr_scheduler_type           = "cosine",
    warmup_ratio                = 0.03,
    optim                       = "adamw_torch_fused",  # Fused AdamW for higher performance and lower CPU overhead
    report_to                   = "none",
    dataloader_num_workers      = NUM_WORKERS,
    dataloader_pin_memory       = pin_mem,
)

class PyTorchTrainer(Trainer):
    def _move_model_to_device(self, model, device):
        pass

trainer = PyTorchTrainer(
    model          = model,
    args           = training_args,
    train_dataset  = train_dataset,
    eval_dataset   = val_dataset,
    data_collator  = DataCollatorForSeq2Seq(
        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
    ),
)

# ── Gradient flow verification ───────────────────────────────────────────────
def verify_gradients(model, train_dataset):
    print("\n--- Verifying Mamba fallback activation & non-zero gradients ---")
    try:
        # Create a clean dummy batch of length 64 with valid labels to test gradient flow and avoid -100 masking
        sample_batch = train_dataset[0]
        sample_input = torch.tensor([sample_batch["input_ids"][:64]], device=model.device)
        sample_labels = sample_input.clone()
            
        # Temporarily run forward/backward pass
        model.zero_grad()
        outputs = model(input_ids=sample_input, labels=sample_labels)
        loss = outputs.loss
        loss.backward()
        
        # Check that Mamba layers have non-zero gradients
        mamba_grads = []
        for name, param in model.named_parameters():
            if "in_proj.lora_" in name or "out_proj.lora_" in name:
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    mamba_grads.append((name, grad_norm))
                else:
                    mamba_grads.append((name, None))
                    
        print(f"Sample loss: {loss.item():.4f}")
        print("Mamba mixer LoRA gradients status:")
        all_nonzero = True
        for name, norm in mamba_grads:
            if norm is None:
                print(f"  ✗ {name}: grad is None")
                all_nonzero = False
            elif norm == 0.0:
                if "lora_A" in name:
                    print(f"  ✓ {name}: grad is ZERO (expected at initialization due to lora_B=0)")
                else:
                    print(f"  ✗ {name}: grad is ZERO")
                    all_nonzero = False
            else:
                print(f"  ✓ {name}: grad norm = {norm:.4e}")
                
        if all_nonzero and len(mamba_grads) > 0:
            print("Mamba fallback verification PASSED: gradients are non-zero.")
        else:
            print("WARNING: Mamba fallback verification FAILED or no Mamba grads found.")
            
        model.zero_grad()
    except Exception as e:
        print(f"WARNING: Gradient flow verification check failed to run: {e}")

# Run verification and immediately free activation memory
verify_gradients(model, train_dataset)
import gc
gc.collect()
torch.cuda.empty_cache()

print("Starting LoRA fine-tuning...")
trainer.train()

ADAPTER_DIR = OUTPUT_DIR / "final_adapter"
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"Adapter saved to {ADAPTER_DIR}")
"""

CELL_PHASE3_CONVERT = r"""# ═══════════════════════════════════════════════
# PHASE 3 — Adapter Conversion
# ═══════════════════════════════════════════════
print("=== PHASE 3: ADAPTER CONVERSION ===")
import re, torch
from pathlib import Path
from safetensors.torch import load_file, save_file

ADAPTER_DIR   = Path("/kaggle/working/outputs_v1/final_adapter")
CONVERTED_DIR = Path("/kaggle/working/outputs_v1/converted_adapter")

def rename_key(k: str) -> str:
    if "base_model.model.model.lm_head" in k:
        return k.replace("base_model.model.model.lm_head", "base_model.model.lm_head")
    return k.replace("base_model.model.model", "base_model.model.backbone")

def convert_adapter(adapter_dir: Path, output_dir: Path) -> None:
    cfg_path = adapter_dir / "adapter_config.json"
    wt_path  = adapter_dir / "adapter_model.safetensors"

    if not cfg_path.exists() or not wt_path.exists():
        raise FileNotFoundError(f"Adapter files missing in {adapter_dir}")

    with open(cfg_path) as f:
        config = json.load(f)

    tensors = load_file(wt_path, device="cpu")
    print(f"Loaded {len(tensors)} tensors.")
    output = {}

    base_names = set()
    for key in tensors:
        if not key.endswith((".lora_A.weight", ".lora_B.weight")):
            if "base_layer" in key or "shared" in key or not any(x in key for x in ["lora_A", "lora_B"]):
                print(f"Skipping base model/non-LoRA tensor: {key}")
                continue
            output[rename_key(key)] = tensors[key]
            continue
        base_names.add(re.sub(r"\.lora_[AB]\.weight$", "", key))

    # Find Mamba gate_proj + x_proj pairs to merge -> in_proj
    mamba_layers = {}
    for base in base_names:
        for proj in ("gate_proj", "x_proj"):
            if f".{proj}" in base:
                lp = base.rsplit(f".{proj}", 1)[0]
                mamba_layers.setdefault(lp, {})[proj] = base

    mamba_merge = {lp: v for lp, v in mamba_layers.items() if len(v) == 2}
    merge_bases  = {b for v in mamba_merge.values() for b in v.values()}

    for base in sorted(base_names):
        if base in merge_bases:
            continue
        lA = tensors[f"{base}.lora_A.weight"]
        lB = tensors[f"{base}.lora_B.weight"]
        rn = rename_key(base)

        if ".experts.w3" in base and lA.numel() == 0:
            continue

        if ".experts.w1" in base or ".experts.w2" in base:
            if lA.shape[0] == 1: lA = lA.expand(lB.shape[0], -1, -1).contiguous()
            if lB.shape[0] == 1: lB = lB.expand(lA.shape[0], -1, -1).contiguous()
            n_exp = lA.shape[0]
            pn = "up_proj" if ".w1" in base else "down_proj"
            for i in range(n_exp):
                exp_rn = re.sub(r"\.experts\.w[12]", f".experts.{i}.{pn}", rn)
                output[f"{exp_rn}.lora_A.weight"] = lA[i].contiguous()
                output[f"{exp_rn}.lora_B.weight"] = lB[i].contiguous()
            continue

        output[f"{rn}.lora_A.weight"] = lA
        output[f"{rn}.lora_B.weight"] = lB

    for lp, projs in sorted(mamba_merge.items()):
        rn_lp   = rename_key(lp)
        ip_base = f"{rn_lp}.in_proj"
        gA = tensors[f"{projs['gate_proj']}.lora_A.weight"].float()
        gB = tensors[f"{projs['gate_proj']}.lora_B.weight"].float()
        xA = tensors[f"{projs['x_proj']}.lora_A.weight"].float()
        xB = tensors[f"{projs['x_proj']}.lora_B.weight"].float()
        rank    = gA.shape[0]
        ip_dim  = gB.shape[0] + xB.shape[0]
        A_cat   = torch.cat([gA, xA], dim=0)
        B_blk   = torch.zeros(ip_dim, 2 * rank)
        B_blk[:gB.shape[0], :rank]   = gB
        B_blk[gB.shape[0]:, rank:]   = xB
        QB, RB  = torch.linalg.qr(B_blk)
        QA, RA  = torch.linalg.qr(A_cat.T)
        U, S, Vh = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        k       = rank
        new_B   = (QB @ U[:, :k]) * S[:k].unsqueeze(0)
        new_A   = Vh[:k, :] @ QA.T
        
        expected_out_features = 10304
        try:
            module_path = rename_key(lp).replace("base_model.model.", "")
            in_proj_module = model.get_submodule(f"{module_path}.in_proj")
            expected_out_features = in_proj_module.out_features
        except Exception:
            pass
            
        if expected_out_features > new_B.shape[0]:
            padded_B = torch.zeros(expected_out_features, new_B.shape[1], dtype=new_B.dtype, device=new_B.device)
            padded_B[:new_B.shape[0], :] = new_B
            new_B = padded_B
            
        output[f"{ip_base}.lora_A.weight"] = new_A.to(gA.dtype)
        output[f"{ip_base}.lora_B.weight"] = new_B.to(gB.dtype)
        print(f"  SVD {lp}: kept {S[:k].sum():.2f}/{S.sum():.2f} ({S[:k].sum()/S.sum()*100:.1f}%)")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(output, output_dir / "adapter_model.safetensors")
    print(f"Saved {len(output)} tensors -> {output_dir / 'adapter_model.safetensors'}")

    target_modules = ["k_proj", "o_proj", "in_proj", "q_proj", "v_proj", "out_proj"]
    if "lm_head" in config.get("target_modules", []):
        target_modules.append("lm_head")
    config["target_modules"] = sorted(target_modules)
    config["base_model_name_or_path"] = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    with open(output_dir / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("adapter_config.json written.")

convert_adapter(ADAPTER_DIR, CONVERTED_DIR)
"""

CELL_PHASE4_VALIDATE = r"""# ═══════════════════════════════════════════════
# PHASE 4 — Adapter Validation
# ═══════════════════════════════════════════════
print("=== PHASE 4: ADAPTER VALIDATION ===")
from safetensors.torch import load_file as _lf

CONVERTED_DIR = Path("/kaggle/working/outputs_v1/converted_adapter")
cfg_path = CONVERTED_DIR / "adapter_config.json"
wt_path  = CONVERTED_DIR / "adapter_model.safetensors"

errors = []

if not cfg_path.exists():  errors.append("adapter_config.json MISSING")
if not wt_path.exists():   errors.append("adapter_model.safetensors MISSING")

if not errors:
    with open(cfg_path) as f:
        cfg = json.load(f)

    REQUIRED_TARGETS = {"k_proj", "o_proj", "in_proj", "q_proj", "v_proj", "out_proj"}
    got = set(cfg.get("target_modules", []))
    if "lm_head" in got:
        REQUIRED_TARGETS.add("lm_head")
    missing_tgt = REQUIRED_TARGETS - got
    if missing_tgt:
        errors.append(f"Missing target_modules: {missing_tgt}")

    if "backbone" not in cfg.get("base_model_name_or_path", ""):
        if cfg.get("base_model_name_or_path","") != "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16":
            errors.append(f"base_model_name_or_path suspicious: {cfg.get('base_model_name_or_path')}")

    tensors = _lf(wt_path, device="cpu")
    keys = list(tensors.keys())
    n_lora_A = sum(1 for k in keys if k.endswith(".lora_A.weight"))
    n_lora_B = sum(1 for k in keys if k.endswith(".lora_B.weight"))
    if n_lora_A != n_lora_B:
        errors.append(f"Asymmetric lora_A ({n_lora_A}) vs lora_B ({n_lora_B})")

    in_proj_present  = any("in_proj.lora_"  in k for k in keys)
    out_proj_present = any("out_proj.lora_" in k for k in keys)
    backbone_prefix  = any(k.startswith("base_model.model.backbone") for k in keys)
    if not in_proj_present:  errors.append("in_proj tensors NOT FOUND in converted adapter")
    if not out_proj_present: errors.append("out_proj tensors NOT FOUND in converted adapter")
    if not backbone_prefix:  errors.append("'backbone' prefix NOT FOUND — key remapping failed")

    print(f"Tensor count:  {len(keys)}")
    print(f"lora_A pairs:  {n_lora_A}")
    print(f"in_proj found: {in_proj_present}")
    print(f"out_proj found:{out_proj_present}")
    print(f"backbone keys: {backbone_prefix}")
    print(f"target_modules:{sorted(got)}")

if errors:
    print("\n[VALIDATION FAILED]")
    for e in errors:
        print(f"  ✗ {e}")
    raise RuntimeError("Adapter validation failed.")
else:
    print("\n[VALIDATION PASSED] — all checks OK")
"""

CELL_PHASE5_PACKAGE = r"""# ═══════════════════════════════════════════════
# PHASE 5 — Package Submission
# ═══════════════════════════════════════════════
print("=== PHASE 5: PACKAGING SUBMISSION ===")
import zipfile, shutil
from pathlib import Path

CONVERTED_DIR  = Path("/kaggle/working/outputs_v1/converted_adapter")
OUTPUT_DIR     = Path("/kaggle/working/outputs_v1")
SUBMISSION_ZIP = Path("/kaggle/working/submission_v1.zip")

# Free up disk space by deleting raw final_adapter and any training checkpoints
print("Cleaning intermediate outputs to free up space...")
try:
    final_adapter_dir = OUTPUT_DIR / "final_adapter"
    if final_adapter_dir.exists():
        shutil.rmtree(final_adapter_dir)
        print("  Deleted raw final_adapter.")
    
    # Delete checkpoints
    for cp in OUTPUT_DIR.glob("checkpoint-*"):
        if cp.is_dir():
            shutil.rmtree(cp)
            print(f"  Deleted {cp.name}")
except Exception as e:
    print(f"  Warning during cleanup: {e}")

print("Writing zip file...")
with zipfile.ZipFile(SUBMISSION_ZIP, "w") as z:
    z.write(CONVERTED_DIR / "adapter_config.json",        "adapter_config.json")
    z.write(CONVERTED_DIR / "adapter_model.safetensors",  "adapter_model.safetensors")

size_mb = SUBMISSION_ZIP.stat().st_size / 1e6
print(f"submission_v1.zip  →  {size_mb:.1f} MB")
print(f"Path: {SUBMISSION_ZIP}")
print()
print("Submit this zip as your competition submission.")
print("The evaluator will load it with:")
print("  vllm.LoRARequest(lora_name='adapter', lora_int_id=1, lora_local_path='<unzipped_dir>')")
"""

# ── Assemble notebook ─────────────────────────────────────────────────────────
CELL_HEADER = """\
# Nemotron-3-Nano-30B LoRA Fine-tuning
**Competition notebook — offline, self-contained.**

Runs Phases 0-5: verify environment → train LoRA → convert adapter → validate → package submission.

**Setup before running:**
1. Attach dataset `pesola/nemotron-sft-assets` (right sidebar → Add Data)
2. GPU Accelerator = RTX 6000 Pro (auto in competition notebooks)
3. Internet = Off
4. Click Run All
"""

_cells = [
    md(CELL_HEADER),
    code(CELL_PHASE0),
    code(CELL_PHASE1),
    code(CELL_PHASE2_TRAIN),
    code(CELL_PHASE3_CONVERT),
    code(CELL_PHASE4_VALIDATE),
    code(CELL_PHASE5_PACKAGE),
]

notebook = {
    "cells": _cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.0"},
        "kaggle": {
            "accelerator": "nvidiaTeslaT4",   # T4 for standalone; competition assigns RTX6000Pro
            "isInternetEnabled": False,
            "language": "python",
            "sourceType": "notebook",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).parent / "competition_notebook.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"Written: {out}")
print(f"Size:    {out.stat().st_size / 1024:.1f} KB")
print()
print("INSTRUCTIONS:")
print("1. Go to https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/code")
print("2. Click 'New Notebook' (this gives you RTX 6000 Pro + competition model auto-attached)")
print("3. File > Import Notebook > upload competition_notebook.ipynb")
print("4. In the sidebar, add dataset: pesola/nemotron-sft-assets")
print("5. Ensure GPU Accelerator = RTX 6000 Pro (auto in competition notebooks)")
print("6. Run All cells")
print("7. Submit the output file: /kaggle/working/submission_v1.zip")
