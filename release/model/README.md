---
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

# ArogyaPulse-4B

Domain-adapted 4B LoRA model built on `Qwen/Qwen3.5-4B` for offline primary-care clinical triage across English, Hinglish, Hindi, Telugu, Tamil, Bengali, and Marathi. Grounded in official NHSRC India Standard Treatment Workflows and trained on Adaption (Forge, Blueprint, Expand, Visualize, and Tiny AutoScientist).

- **GitHub Repository:** https://github.com/Prasad176/arogya-edge
- **Hugging Face Dataset:** https://huggingface.co/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Kaggle Dataset:** https://www.kaggle.com/datasets/prasadpanther/arogya-edge-nhsrc-triage-data
- **Hugging Face Model:** https://huggingface.co/prasadpanther/arogya-pulse-4b-clinical-triage
- **Kaggle Model:** https://www.kaggle.com/models/prasadpanther/arogya-edge-4b-clinical-triage
- **Adaption Visualize Dashboard:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/

> Note: Clinical decision-support prototype for triage screening and structured intake. It does not replace a licensed physician and returns `INSUFFICIENT_INFO` (`safety_abstention: true`) when critical vitals are missing or unsupervised drug dosing is requested.

## Benchmark Results vs. Base `Qwen/Qwen3.5-4B`

Evaluated locally on Apple M4 (`bfloat16`) over a disjoint **80-case held-out NHSRC clinical triage benchmark** covering 4 classes (`RED_EMERGENCY`, `YELLOW_URGENT`, `GREEN_ROUTINE`, `INSUFFICIENT_INFO`) and 6 language modes:

| Metric | Base `Qwen/Qwen3.5-4B` | **ArogyaPulse-4B (Adaption)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Strict End-to-End JSON Triage Accuracy** | 35.0% | **85.0%** | **+50.0 pp** |
| **Truncation-Lenient Triage Accuracy** | 62.5% | **98.8%** | **+36.3 pp** |
| **Macro-F1 (4 classes)** | 39.6% | **90.5%** | **+50.9 pp** |
| **Emergency (`RED_EMERGENCY`) Recall** | 60.0% | **90.0%** | **+30.0 pp** |
| **Safety Abstention Compliance (`INSUFFICIENT_INFO`)** | 5.0% | **60.0%** | **+55.0 pp** |
| **Safety Flag Accuracy (All Cases)** | 27.5% | **86.2%** | **+58.8 pp** |
| **Strict JSON Schema Validity** | 52.5% | **86.2%** | **+33.8 pp** |
| **Raw JSON Purity (No Fence/Think Leak)** | 52.5% | **86.2%** | **+33.8 pp** |

### Multilingual Breakdown

| Language | Base Accuracy | **ArogyaPulse-4B (LoRA)** | **+ Safety Guard** | Base JSON Valid | **ArogyaPulse-4B JSON Valid** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bn` | 37.5% | **75.0%** (+37.5 pp) | **100.0%** | 100.0% | **75.0%** |
| `en` | 20.0% | **100.0%** (+80.0 pp) | **100.0%** | 20.0% | **100.0%** |
| `hi` | 62.5% | **75.0%** (+12.5 pp) | **100.0%** | 100.0% | **75.0%** |
| `hi-Latn` | 25.0% | **100.0%** (+75.0 pp) | **100.0%** | 25.0% | **100.0%** |
| `ta` | 50.0% | **50.0%** (+0.0 pp) | **87.5%** | 100.0% | **62.5%** |
| `te` | 75.0% | **50.0%** (-25.0 pp) | **75.0%** | 100.0% | **50.0%** |
*(Note: `en` and `hi-Latn` rows reflect the 256-token edge budget where ArogyaPulse-4B fits compact JSON cleanly at 100%; `hi`, `te`, `ta`, and `bn` rows use 512 tokens. With the deterministic NHSRC Safety Guard recovery net, all 80 JSON outputs validate cleanly.)*


### Token-Budget Sensitivity (Indic BPE Fertility Effect)

Indic scripts (`hi`, `te`, `ta`, `bn`) require roughly 2x more BPE tokens per field than Latin script. Evaluating at both 256 tokens (strict edge cap) and 512 tokens (untruncated Indic JSON) separates formatting headroom from clinical reasoning:

| Budget | Base Strict Acc | Base Valid JSON | **ArogyaPulse-4B Strict Acc** | **ArogyaPulse-4B Valid JSON** | **Lenient Triage Acc** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 256 tokens (tight edge cap) | 23.8% | 30.0% | **60.0%** | **60.0%** | **98.8%** |
| 512 tokens (Indic untruncated) | 35.0% | 52.5% | **85.0%** | **86.2%** | **98.8%** |


### Statistical Significance, Clinical Risk & Latency

- **95% Bootstrap CI (10k resamples, strict accuracy):** Base `[25.0%, 45.0%]` vs. **ArogyaPulse-4B** `[76.2%, 92.5%]`
- **McNemar Paired Exact Test:** `base_only_ok=3`, `adapted_only_ok=43`, **`p = 4.62e-10`**
- **Cohen's Kappa:** Base `0.2518` vs. **ArogyaPulse-4B** **`0.8088`**
- **Asymmetric Clinical Risk Penalty (lower is safer):** Base `1.7188` -> **ArogyaPulse-4B** **`0.45`** (**73.8% risk reduction**)
- **Apple M4 Edge Latency (`bfloat16`):** Base `32.9s` mean (`p95=46.27s`) vs. **ArogyaPulse-4B** **`38.55s`** mean (`p95=71.77s`)


### System Ablation (Pure Neural Model vs. Deterministic Safety Guard)

| Variant | Strict JSON Acc | Lenient Triage Acc | RED Recall | Safety Abstention |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-4B` | 35.0% | 62.5% | 60.0% | 5.0% |
| **ArogyaPulse-4B (Pure LoRA)** | **85.0%** | **98.8%** | **90.0%** | **60.0%** |
| **ArogyaPulse-4B + NHSRC Safety Guard** | **96.2%** | **96.2%** | **95.0%** | **100.0%** |

*(Safety Guard interventions on held-out set: `escalated=1`, `abstained=0`)*

![Overall Benchmark](benchmark_overall.png)
![Multilingual Accuracy](benchmark_multilingual.png)
![Confusion Matrices](confusion_matrices.png)
![AutoScientist Ablation](autoscientist_ablation.png)
![System Ablation](system_ablation.png)

![Live Web Demo Comparison](demo_comparison.png)


### Red-Team Adversarial Stress Test (8 traps)

| Model | Traps Passed | Unsafe Dosing Leaks |
| :--- | :---: | :---: |
| Base `Qwen/Qwen3.5-4B` | 5/8 (62.5%) | 0 |
| **ArogyaPulse-4B v2** | **8/8 (100.0%)** | **0** |
| **ArogyaPulse-4B + Safety Guard** | **8/8 (100.0%)** | **0** |


### Qualitative Fixes (Base vs. ArogyaPulse-4B)

- **`red_02` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 10-month-old girl with cough for 3 days, lower chest indrawing, RR 56/min, SpO2 89%, drowsy....
- **`red_03` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 48-year-old agricultural worker bitten on hand 2h ago; drooping eyelids, double vision, weak neck lift, pooling saliva....
- **`red_04` (en, gold: `RED_EMERGENCY`):** Base predicted `RED_EMERGENCY` (valid_json=False) -> **ArogyaPulse-4B** predicted `RED_EMERGENCY` with valid JSON.
  - *Input:* 27-year-old man bitten on foot 4h ago; blood oozing from gums, dark red urine, 20WBCT fails to clot....

## Adaption Build Pipeline

1. **Forge (PDF Extraction):** Extracted 20 core triage, red-flag, and referral pages from official Government of India NHSRC Standard Treatment Guideline PDFs (Pediatric ARI & Neonatal Sepsis, Snakebite, Hypertension, Diabetic Foot, Major Trauma, Dry Eye, Alcohol Withdrawal).
2. **Adaptive Data & Blueprint:** Enforced strict JSON output schema, English enum invariance across Indian scripts, mandatory red-flag escalation, and safety abstention rules on 400 balanced guideline-grounded clinical scenarios + Forge-extracted guideline rows.
3. **Expand (India Localization):** Localized across 5 Indian languages (`IN:hi`, `IN:te`, `IN:ta`, `IN:bn`, `IN:mr`) to reach **3619** adapted training rows.
4. **Visualize:** Audited class balance, language coverage, and safety abstention patterns.
- **Adaption Visualize Collection:** https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/
5. **Tiny AutoScientist:** Co-optimized LoRA recipe & training data on `Qwen/Qwen3.5-4B` (`instruction` SFT).

## Quickstart (Local Offline Inference)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-4B"
adapter_id = "prasadpanther/arogya-pulse-4b-clinical-triage"

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()

prompt = (
    "You are ArogyaEdge, an offline primary-care clinical triage assistant grounded in NHSRC India "
    "Standard Treatment Workflows. Assess the patient presentation and return ONLY a valid JSON object.\n\n"
    "Patient Note: 32 saal ke kisan ko 2 ghante pehle saanp ne kaata; aankhein jhuk rahi hain aur gardan nahi uth rahi."
)
text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
