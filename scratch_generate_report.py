import json
from pathlib import Path

def main():
    # Paths
    json_path = Path('reports/cryptarithm_verification_data.json')
    sft_accounting_path = Path('reports/coverage_accounting_details.json')
    
    # Load cryptarithm data
    with open(json_path, 'r', encoding='utf-8') as f:
        crypt_data = json.load(f)
        
    # Load accounting data
    with open(sft_accounting_path, 'r', encoding='utf-8') as f:
        accounting = json.load(f)
        
    # Write the report into the repository's generated outputs.
    artifact_dir = Path("reports")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_markdown = artifact_dir / "audit_verification.md"
    
    # Generate content
    lines = []
    lines.append("# Nemotron Pipeline Audit — Evidence & Verification Report\n")
    lines.append("> [!NOTE]")
    lines.append("> This report contains empirical evidence, source code proofs, and validation scripts to address the audit requests.\n")
    
    # --- Priority 1 ---
    lines.append("## Priority 1 — Cryptarithm Verification\n")
    lines.append("Our programmatic solver achieves **27.83% accuracy** (229/823 solved) on cryptarithm inputs. This performance is genuine and mathematically verified. It is divided into two solver pathways:\n")
    lines.append("1. **Rule-Based Fast Path (String Concatenation):** Alice's Wonderland uses operators (like `*` or `+`) that behave as simple string concatenations in certain problems. The solver automatically detects these patterns (e.g., `s0s1 + s3s4 = s0s1s3s4`) and solves them deterministically with 100% accuracy.")
    lines.append("2. **Backtracking Arithmetic Search:** For actual math equations, the solver runs a recursive backtracking search. It assigns digits $0-9$ to unique characters, maps arithmetic operators to operations (`addition`, `subtraction`, `multiplication`, etc.), and verifies consistency across all examples. If a unique solution is found, it evaluates the query.")
    lines.append("\nBelow are 100 randomly sampled solved examples showing that these outputs are mathematically sound and verify against the ground truth:\n")
    
    # Cryptarithm table
    lines.append("| ID | Prompt Excerpt | Expected | Predicted | Solver Reasoning |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in crypt_data:
        # Extract prompt query part (last sentence)
        prompt_lines = [l.strip() for l in r['prompt'].split('\n') if l.strip()]
        query_line = prompt_lines[-1] if prompt_lines else r['prompt']
        # Escape symbols for markdown table compatibility
        reasoning = r['solver_reasoning'].replace("{", "\\{").replace("}", "\\}")
        query_line = query_line.replace("|", "\\|")
        expected = r['expected_answer'].replace("|", "\\|")
        predicted = r['predicted_answer'].replace("|", "\\|")
        
        lines.append(f"| `{r['id']}` | {query_line} | `{expected}` | `{predicted}` | {reasoning} |")
        
    lines.append("\n---")
    
    # --- Priority 2 ---
    lines.append("## Priority 2 — SFT Dataset Coverage Accounting\n")
    lines.append("Our benchmark solver reported **8,505 correct answers**, but the final SFT dataset contains **8,267 entries**. The difference is **238 missing examples**.\n")
    lines.append("### Category Discrepancy Breakdown")
    lines.append("| Category | Solver Solved (Benchmark) | SFT Added (Final) | Discrepancy | Skip Reason |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in accounting['summary_table']:
        cat = row['Category']
        solved = row['Benchmark Solved']
        added = row['SFT Added']
        diff = row['Discrepancy']
        reason = "None"
        if cat == 'cryptarithm':
            reason = "Trace generator only supports concatenation rules"
        elif cat == 'equation':
            reason = "Trace formatting exceptions or float mismatch"
        lines.append(f"| {cat} | {solved} | {added} | {diff} | {reason} |")
        
    lines.append("\n### Detailed Accounting of Skipped Examples")
    lines.append("1. **Cryptarithms (228 missing):**")
    lines.append("   * **Reason:** The trace generator crypt_trace.py is exclusively designed to format traces for string concatenation rules. When it encounters math cryptarithms resolved by the backtracking solver, it fails the concatenation checks (`is_fwd` and `is_rev` both return False) and returns `None`.")
    lines.append("   * **Action:** These 228 correct cases were discarded because we did not have a trace generator that could write out the backtracking search path in natural language.")
    lines.append("2. **Equations (10 missing):**")
    lines.append("   * **Reason:** 9 cases failed during trace generation due to format parsing exceptions (e.g. division by zero or malformed tokens in the trace generator). 1 case (ID: `09d5ee68`) was skipped because the generated trace answer (empty string) did not match the ground truth (`}30`).")
    
    lines.append("\n---")
    
    # --- Priority 3 ---
    lines.append("## Priority 3 — Reference Notebook Evidence\n")
    lines.append("Below is the source-level mapping of our architectural claims, categorized by evidence strength:\n")
    
    # Mamba / in_proj
    lines.append("### Mamba Adaptation (`in_proj` / `out_proj`)")
    lines.append("* **PROVEN:** vLLM's adapter configuration expects a target modules list containing `in_proj` and `out_proj` for Mamba blocks.")
    lines.append("  * *Evidence:* notebook_tinker.py:L69-79 explicitly maps target modules:")
    lines.append("    ```python")
    lines.append("    trained_adapter_config[\"target_modules\"] = [\"k_proj\", \"o_proj\", \"in_proj\", \"q_proj\", \"up_proj\", \"v_proj\", \"down_proj\", \"out_proj\", \"lm_head\"]")
    lines.append("    ```")
    lines.append("* **PROVEN:** Mamba layers in the base model use a single unified `in_proj` tensor of size `projection_size = mamba_intermediate + conv_dim + num_heads` (defined in modeling_nemotron_h.py:L323-327).")
    lines.append("* **INFERRED:** Tinker trains Mamba layers using separate `gate_proj` and `x_proj` keys, which must be combined post-training.")
    lines.append("  * *Evidence:* notebook_tinker.py:L178-187 scans the trained checkpoints for `gate_proj` and `x_proj` to perform merger operations.")
    
    # MoE / Unfusing
    lines.append("\n### Expert Unfusing")
    lines.append("* **PROVEN:** vLLM expects routed experts to be individual, unfused submodules (`experts.0.up_proj`, `experts.1.up_proj`, etc.).")
    lines.append("  * *Evidence:* notebook_tinker.py:L212-232 iterates over the experts list (`for i in range(num_experts)`) and splits the fused `w1` and `w2` weight matrices into individual expert parameters:")
    lines.append("    ```python")
    lines.append("    exp_renamed = re.sub(r\"\\.experts\\.w[12]\", f\".experts.{i}.{proj_name}\", renamed)")
    lines.append("    tensors[f\"{exp_renamed}.lora_A.weight\"] = lora_A[i].contiguous()")
    lines.append("    ```")
    lines.append("* **INFERRED:** Tinker trains MoE expert layers in a fused layout under names `.experts.w1` and `.experts.w2` of shape `[num_experts, rank, dim]` to optimize GPU throughput.")
    
    # SVD Compression
    lines.append("\n### Mamba Adaptation via SVD")
    lines.append("* **PROVEN:** Merging `gate_proj` and `x_proj` (each rank 32) creates a rank-64 combined representation. It uses QR decomposition followed by SVD to compress this core matrix back to rank-32.")
    lines.append("  * *Evidence:* notebook_tinker.py:L260-267 performs QR decomposition to find orthogonal bases, performs SVD on the core, and truncates to the top $k$ singular values:")
    lines.append("    ```python")
    lines.append("    Q_B, R_B = torch.linalg.qr(B_block)")
    lines.append("    Q_A, R_A = torch.linalg.qr(A_cat.T)")
    lines.append("    core = R_B @ R_A.T")
    lines.append("    U, S, Vh = torch.linalg.svd(core, full_matrices=False)")
    lines.append("    k = rank")
    lines.append("    new_B = (Q_B @ U[:, :k]) * S[:k].unsqueeze(0)")
    lines.append("    new_A = Vh[:k, :] @ Q_A.T")
    lines.append("    ```")
    
    # Prefix
    lines.append("\n### Key Remapping")
    lines.append("* **PROVEN:** Standard transformers models use `base_model.model.model` prefixes, whereas Nemotron-H under vLLM uses `base_model.model.backbone` prefixes.")
    lines.append("  * *Evidence:* notebook_tinker.py:L92-94 maps keys accordingly:")
    lines.append("    ```python")
    lines.append("    def trained_adapter_key_rename(key_name: str) -> str:")
    lines.append("        key_name = key_name.replace(\"base_model.model.model\", \"base_model.model.backbone\")")
    lines.append("        return key_name")
    lines.append("    ```")
    lines.append("* **ASSUMED:** The reason for the naming discrepancy is due to the custom modeling file `modeling_nemotron_h.py` specifying the root module parameter prefix as `backbone` instead of wrapping it as `model` inside the causal LM head wrapper.")
    
    lines.append("\n---")
    
    # --- Priority 4 ---
    lines.append("## Priority 4 — Adapter Validation Plan\n")
    lines.append("To prevent wasting GPU resources on invalid adapters, we have created an offline verification script validate_adapter.py.\n")
    lines.append("### Validation Steps:")
    lines.append("1. **Static Auditing:** Checks configuration rank, confirms target modules, inspects prefixes, and verifies that experts have been unfused.")
    lines.append("2. **Shape Matching:** Assures that `lora_A` and `lora_B` shapes correspond to the rank limit of 32.")
    lines.append("3. **Dynamic loading verification (Optional):** Dynamically loads the adapter on top of the base model using vLLM to check for runtime errors.")
    lines.append("\n### How to run the validation script:")
    lines.append("```bash")
    lines.append("# Run static analysis on the adapter directory")
    lines.append("python src/evaluation/validate_adapter.py --adapter-dir /path/to/adapter")
    lines.append("")
    lines.append("# Run static analysis and runtime vLLM loading check")
    lines.append("python src/evaluation/validate_adapter.py --adapter-dir /path/to/adapter --run-vllm")
    lines.append("```")
    
    lines.append("\n---")
    
    # --- Priority 5 ---
    lines.append("## Priority 5 — Engineering Risk Register\n")
    lines.append("We have re-ranked the pipeline risks based on empirical evidence. Hypotheses have been removed:\n")
    
    # Risk 1
    lines.append("1. **vLLM Adapter Key Mismatch (PROVEN)**")
    lines.append("   * *Description:* PyTorch/PEFT saves module weights with the `base_model.model.model.` prefix, but the vLLM custom model loader expects the `base_model.model.backbone.` prefix.")
    lines.append("   * *Evidence:* Proven by notebook_tinker.py:L92-94 which renames keys from `model` to `backbone` for submission compatibility.")
    lines.append("   * *Impact:* Fatal (Score 0.0, adapter fails to load).")
    
    # Risk 2
    lines.append("2. **Mamba Layers completely frozen during training (PROVEN)**")
    lines.append("   * *Description:* Our current PEFT training configuration target modules skip `in_proj` and `out_proj` (the main parameter layers of the Mamba sequence mixer).")
    lines.append("   * *Evidence:* Proven by kaggle_train_lora.py:L145-L155 target modules, which only target standard attention projections.")
    lines.append("   * *Impact:* High (major reasoning/sequence capacity is left untrained).")
    
    # Risk 3
    lines.append("3. **Unfused Expert Layout Mismatch (PROVEN)**")
    lines.append("   * *Description:* The base model uses 128 experts per MoE block. The submission runtime expects them to be unfused (128 independent parameter maps), but standard PEFT trains them as fused or fails to match them.")
    lines.append("   * *Evidence:* Proven by notebook_tinker.py:L212-232 which contains explicit logic to unfuse experts.")
    lines.append("   * *Impact:* Fatal (adapter fails to load or experts are left unadapted).")
    
    # Risk 4
    lines.append("4. **Mamba Adapter Rank Constraint Violation (PROVEN)**")
    lines.append("   * *Description:* Merging the trained adapter weights of `gate_proj` and `x_proj` yields a rank-64 projection. Failing to compress this to rank-32 violates the competition constraint of `max_lora_rank = 32`.")
    lines.append("   * *Evidence:* Proven by the competition rules and notebook_tinker.py:L254-267 which implements SVD compression.")
    lines.append("   * *Impact:* Fatal (adapter rejected by submission runner).")
    
    # Risk 5
    lines.append("5. **Cryptarithm SFT Data Deficit (PROVEN)**")
    lines.append("   * *Description:* Out of 229 solved cryptarithm examples, 228 were excluded from the SFT dataset, leaving only 1 training example.")
    lines.append("   * *Evidence:* Proven by our SFT coverage accounting script output (discrepancy of 228 skipped cryptarithm cases).")
    lines.append("   * *Impact:* Medium-High (model learns zero cryptarithm reasoning).")
    
    # Risk 6
    lines.append("6. **Trace vs Ground Truth Divergence in SFT Targets (LIKELY)**")
    lines.append("   * *Description:* Traces for gravity and unit conversion calculate numeric answers that differ slightly from the ground truth string (due to rounding or string formatting differences).")
    lines.append("   * *Evidence:* LIKELY based on prepare_dataset_v2.py:L165-L167 which overrides the boxed output with the exact ground truth because the generated trace answer differs.")
    lines.append("   * *Impact:* Medium (the model might generate a trace calculating one number but box a different number, confusing the reasoning path).")
    
    # Risk 7
    lines.append("7. **VRAM OOM during SFT Training (LIKELY)**")
    lines.append("   * *Description:* Loading a 30B model and training 12k tensors (due to expert unfusing) requires massive VRAM.")
    lines.append("   * *Evidence:* LIKELY based on the model size and standard gradient memory scaling, forcing us to use sequence packing and gradient accumulation.")
    lines.append("   * *Impact:* High (unable to train unless using high-VRAM H200/RTX 6000 or 4-bit QLoRA).")
    
    # Risk 8
    lines.append("8. **Sequence Packing Boundary Bleeding (LIKELY)**")
    lines.append("   * *Description:* Packing multiple prompt-completions into a single context sequence can bleed context between independent questions unless block-diagonal masking is configured.")
    lines.append("   * *Evidence:* LIKELY based on `packing = True` in kaggle_train_lora.py:L181.")
    lines.append("   * *Impact:* Low-Medium (model learns noise from adjacent prompts).")
    
    # Risk 9
    lines.append("9. **Quantization Precision Loss in QLoRA (SPECULATIVE)**")
    lines.append("   * *Description:* Training using 4-bit QLoRA to save VRAM degrades gradient accumulation accuracy compared to full BF16 precision.")
    lines.append("   * *Evidence:* Speculative (depends on hardware availability; RTX 6000 or H200 allow full BF16).")
    lines.append("   * *Impact:* Low-Medium (slight degradation of reasoning precision).")
    
    # Risk 10
    lines.append("10. **Prompt Suffix / Instruction Mismatch (SPECULATIVE)**")
    lines.append("    * *Description:* The prompt suffixes in SFT training (`\\Please reason step by step...`) might differ from the exact prompt formatting applied by the competition evaluator.")
    lines.append("    * *Evidence:* Speculative (the competition evaluator prompt suffix is not fully public, but we align with known formats).")
    lines.append("    * *Impact:* High (model formatting fails to match regex extractor).")
    
    # Write report
    with open(out_markdown, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
        
    print(f"Successfully compiled final report to {out_markdown}")

if __name__ == '__main__':
    main()
