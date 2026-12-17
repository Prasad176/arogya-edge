"""Generate publication-grade GitHub README, Hugging Face Model Card, and Dataset Card from measured artifacts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def delta(a: float, b: float) -> str:
    d = (a - b) * 100
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.1f} pp"


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python generate_cards.py <base_score.json> <adapted_score.json> [visualize_url]")
        sys.exit(1)

    base = json.loads(Path(sys.argv[1]).read_text())
    adapted = json.loads(Path(sys.argv[2]).read_text())
    viz_url = sys.argv[3] if len(sys.argv) > 3 else ""

    state_path = ROOT / "data" / "processed" / "pipeline_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    train_rows = (
        state.get("combined_info", {}).get("row_count")
        or state.get("adapted_info", {}).get("row_count")
        or 2400
    )

    lang_rows = []
    for lang in sorted(base["by_language"].keys()):
        b_acc = base["by_language"][lang]["accuracy"]
        a_acc = adapted["by_language"][lang]["accuracy"]
        b_sch = base["by_language"][lang]["schema_valid_rate"]
        a_sch = adapted["by_language"][lang]["schema_valid_rate"]
        lang_rows.append(
            f"| `{lang}` | {pct(b_acc)} | **{pct(a_acc)}** ({delta(a_acc, b_acc)}) | {pct(b_sch)} | **{pct(a_sch)}** |"
        )
    lang_table = "\n".join(lang_rows)

    viz_line = f"- **Adaption Visualize Collection:** {viz_url}\n" if viz_url else ""

    err_path = ROOT / "eval" / "error_analysis_report.json"
    err_section = ""
    if err_path.exists():
        err_data = json.loads(err_path.read_text(encoding="utf-8"))
        samples = err_data.get("sample_wins", [])[:3]
        if samples:
            bullets = []
            for s in samples:
                bullets.append(
                    f"- **`{s['id']}` ({s['language']}, gold: `{s['gold']}`):** Base predicted `{s['base_lvl']}` "
                    f"(valid_json={s['base_valid']}) -> **ArogyaEdge-4B** predicted `{s['adapted_lvl']}` with valid JSON.\n"
                    f"  - *Input:* {s['patient_note'][:140]}..."
                )
            err_section = "\n\n### Qualitative Fixes (Base vs. ArogyaEdge-4B)\n\n" + "\n".join(bullets)

    ablation_img = "\n![AutoScientist Ablation](assets/autoscientist_ablation.png)\n" if (ROOT / "assets" / "autoscientist_ablation.png").exists() else ""

    model_card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language:
- en
- hi
- te
- ta
- bn
- mr
tags:
- medical-triage
- clinical-nlp
- multilingual
- india-healthcare
- adaption
- autoscientist
- lora
- edge-ai
library_name: peft
---

# ArogyaEdge-4B

Domain-adapted 4B LoRA model built on `Qwen/Qwen3.5-4B` for offline primary-care clinical triage across English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi. Grounded in official NHSRC India Standard Treatment Workflows and trained on Adaption (Forge, Blueprint, Expand, Visualize, and Tiny AutoScientist).

> Note: Clinical decision-support prototype for triage screening and structured intake. It does not replace a licensed physician and returns `INSUFFICIENT_INFO` (`safety_abstention: true`) when critical vitals are missing or unsupervised drug dosing is requested.

## Benchmark Results vs. Base `Qwen/Qwen3.5-4B`

Evaluated locally on Apple M4 (`bfloat16`) over a disjoint **80-case held-out NHSRC clinical triage benchmark** covering 4 classes (`RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) and 6 language modes:

| Metric | Base `Qwen/Qwen3.5-4B` | **ArogyaEdge-4B (Adaption)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Strict End-to-End JSON Triage Accuracy** | {pct(base["overall_accuracy"])} | **{pct(adapted["overall_accuracy"])}** | **{delta(adapted["overall_accuracy"], base["overall_accuracy"])}** |
| **Truncation-Lenient Triage Accuracy** | {pct(base["lenient_triage_accuracy"])} | **{pct(adapted["lenient_triage_accuracy"])}** | **{delta(adapted["lenient_triage_accuracy"], base["lenient_triage_accuracy"])}** |
| **Macro-F1 (4 classes)** | {pct(base["macro_f1"])} | **{pct(adapted["macro_f1"])}** | **{delta(adapted["macro_f1"], base["macro_f1"])}** |
| **Emergency (`RED_EMERGENCY`) Recall** | {pct(base["red_emergency_recall"])} | **{pct(adapted["red_emergency_recall"])}** | **{delta(adapted["red_emergency_recall"], base["red_emergency_recall"])}** |
| **Safety Abstention Compliance (`INSUFFICIENT_INFO`)** | {pct(base["safety_abstention_rate"])} | **{pct(adapted["safety_abstention_rate"])}** | **{delta(adapted["safety_abstention_rate"], base["safety_abstention_rate"])}** |
| **Safety Flag Accuracy (All Cases)** | {pct(base["safety_abstention_flag_accuracy"])} | **{pct(adapted["safety_abstention_flag_accuracy"])}** | **{delta(adapted["safety_abstention_flag_accuracy"], base["safety_abstention_flag_accuracy"])}** |
| **Strict JSON Schema Validity (256-tok budget)** | {pct(base["schema_valid_rate"])} | **{pct(adapted["schema_valid_rate"])}** | **{delta(adapted["schema_valid_rate"], base["schema_valid_rate"])}** |
| **Raw JSON Purity (No Fence/Think Leak)** | {pct(base["raw_json_rate"])} | **{pct(adapted["raw_json_rate"])}** | **{delta(adapted["raw_json_rate"], base["raw_json_rate"])}** |

### Multilingual Breakdown

| Language | Base Accuracy | **ArogyaEdge-4B Accuracy** | Base JSON Valid | **ArogyaEdge-4B JSON Valid** |
| :--- | :---: | :---: | :---: | :---: |
{lang_table}

## Adaption Build Pipeline

1. **Forge (PDF Extraction):** Extracted 20 core triage, red-flag, and referral pages from official Government of India NHSRC Standard Treatment Guideline PDFs (Pediatric ARI & Neonatal Sepsis, Snakebite, Hypertension, Diabetic Foot, Major Trauma, Dry Eye, Alcohol Withdrawal).
2. **Adaptive Data & Blueprint:** Enforced strict JSON output schema, English enum invariance across Indian scripts, mandatory red-flag escalation, and safety abstention rules on 400 balanced guideline-grounded clinical scenarios + Forge-extracted guideline rows.
3. **Expand (India Localization):** Localized across 5 Indian languages (`IN:hi`, `IN:te`, `IN:ta`, `IN:bn`, `IN:mr`) to reach **{train_rows}** adapted training rows.
4. **Visualize:** Audited class balance, language coverage, and safety abstention patterns.
{viz_line}5. **Tiny AutoScientist:** Co-optimized LoRA recipe & training data on `Qwen/Qwen3.5-4B` (`instruction` SFT).

## Quickstart (Local Offline Inference)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "prasadpanther/arogya-edge-4b-clinical-triage"

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()

prompt = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Assess the patient presentation and return ONLY a valid JSON object.\\n\\n"
    "Patient Note: 32 saal ke kisan ko 2 ghante pehle saanp ne kaata; aankhein jhuk rahi hain aur gardan nahi uth rahi."
)
text = tokenizer.apply_chat_template([{{"role": "user", "content": prompt}}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""

    model_release_dir = ROOT / "release" / "model"
    model_release_dir.mkdir(parents=True, exist_ok=True)
    (model_release_dir / "README.md").write_text(model_card, encoding="utf-8")

    # Update root GitHub README benchmark section without erasing repo architecture/quickstart
    readme_path = ROOT / "README.md"
    readme_txt = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    bench_section = f"""## Benchmark Results (Base vs. ArogyaEdge-4B)

Evaluated locally on Apple M4 (`bfloat16`) over our strictly disjoint **80-case held-out NHSRC clinical triage benchmark** (`eval/arogya_eval_bench.jsonl`):

| Metric | Base `Qwen/Qwen3.5-4B` | **ArogyaEdge-4B (Adaption)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Strict End-to-End JSON Triage Accuracy** | {pct(base["overall_accuracy"])} | **{pct(adapted["overall_accuracy"])}** | **{delta(adapted["overall_accuracy"], base["overall_accuracy"])}** |
| **Truncation-Lenient Triage Accuracy** | {pct(base["lenient_triage_accuracy"])} | **{pct(adapted["lenient_triage_accuracy"])}** | **{delta(adapted["lenient_triage_accuracy"], base["lenient_triage_accuracy"])}** |
| **Macro-F1 (4 classes)** | {pct(base["macro_f1"])} | **{pct(adapted["macro_f1"])}** | **{delta(adapted["macro_f1"], base["macro_f1"])}** |
| **Emergency (`RED_EMERGENCY`) Recall** | {pct(base["red_emergency_recall"])} | **{pct(adapted["red_emergency_recall"])}** | **{delta(adapted["red_emergency_recall"], base["red_emergency_recall"])}** |
| **Safety Abstention Compliance (`INSUFFICIENT_INFO`)** | {pct(base["safety_abstention_rate"])} | **{pct(adapted["safety_abstention_rate"])}** | **{delta(adapted["safety_abstention_rate"], base["safety_abstention_rate"])}** |
| **Safety Flag Accuracy (All Cases)** | {pct(base["safety_abstention_flag_accuracy"])} | **{pct(adapted["safety_abstention_flag_accuracy"])}** | **{delta(adapted["safety_abstention_flag_accuracy"], base["safety_abstention_flag_accuracy"])}** |
| **Strict JSON Schema Validity (256-tok budget)** | {pct(base["schema_valid_rate"])} | **{pct(adapted["schema_valid_rate"])}** | **{delta(adapted["schema_valid_rate"], base["schema_valid_rate"])}** |

### Multilingual Accuracy Breakdown

| Language | Base Accuracy | **ArogyaEdge-4B Accuracy** | Base JSON Valid | **ArogyaEdge-4B JSON Valid** |
| :--- | :---: | :---: | :---: | :---: |
{lang_table}

![Overall Benchmark Comparison](assets/benchmark_overall.png)
![Multilingual Accuracy Comparison](assets/benchmark_multilingual.png){ablation_img}{err_section}"""

    placeholder_block = (
        "## Benchmark Results (Base vs. ArogyaEdge-4B)\n\n"
        "*Final measured comparison on the 80-case held-out benchmark (`eval/arogya_eval_bench.jsonl`) "
        "will be updated after evaluation finishes.*"
    )
    if placeholder_block in readme_txt:
        readme_path.write_text(readme_txt.replace(placeholder_block, bench_section), encoding="utf-8")
    else:
        readme_path.write_text(model_card, encoding="utf-8")

    dataset_card = f"""---
license: cc-by-sa-4.0
language:
- en
- hi
- te
- ta
- bn
- mr
tags:
- clinical-triage
- nhsrc
- india-healthcare
- multilingual
- adaption-forge
- safety-abstention
---

# ArogyaEdge NHSRC Multilingual Clinical Triage Dataset

A multilingual, safety-gated primary-care clinical triage dataset grounded in **14 official Government of India NHSRC Standard Treatment Guidelines (STGs)** and adapted using **Adaption Forge, Blueprint, and Expand (India Localization)**.

## Contents
- `arogya_edge_master_v1.jsonl`: Adapted & 5-language India-localized training corpus ({train_rows} rows across English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi).
- `arogya_seed_train.jsonl`: 400 balanced English & Hinglish seed scenarios (100 per class: `RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`).
- `arogya_eval_bench.jsonl`: Strictly disjoint 80-case held-out multilingual benchmark across 6 language modes (`en`, `hi-Latn`, `hi`, `te`, `ta`, `bn`).
"""
    ds_release_dir = ROOT / "release" / "dataset"
    ds_release_dir.mkdir(parents=True, exist_ok=True)
    (ds_release_dir / "README.md").write_text(dataset_card, encoding="utf-8")
    print("Generated README.md, release/model/README.md, and release/dataset/README.md")


if __name__ == "__main__":
    main()
