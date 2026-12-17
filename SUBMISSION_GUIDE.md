# ArogyaEdge — HackCulture Submission Guide

## Form Fields (hackculture.io/my-events/manage/6b2371f762e43548fc500617?tab=submissions)

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `ArogyaEdge: Offline Multilingual Clinical Triage & Safety-Gated SOAP SLM`
- **Additional URL:** `https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/`

*(Final benchmark numbers, Hugging Face link, Kaggle link, and GitHub link will be filled automatically once Tiny AutoScientist training, held-out evaluation, and open-weight publication finish.)*

---

## LinkedIn Post Draft (Required — tag Adaption & HackCulture)

> Excited to release **ArogyaEdge-4B**, an offline-capable, multilingual clinical triage & safety-gated SOAP small language model built for the **Adaptive Intelligence Challenge** hosted by **@Adaption** & **@HackCulture**!
>
> Off-the-shelf 4B models often struggle in Indian primary care: they hallucinate emergency thresholds, misclassify non-severe vs. urgent protocols, break strict JSON schemas under tight token budgets, and fail to abstain on incomplete or unsafe dosing queries—especially in Hindi, Hinglish, Telugu, Tamil, Bengali, and Marathi.
>
> Using the full **Adaption** stack:
> 1. **Forge:** Extracted core red-flag, triage, and referral algorithms from official Government of India **NHSRC Standard Treatment Guidelines**.
> 2. **Adaptive Data + Blueprint + Expand:** Built a balanced 3,619-row clinical corpus across **7 Indian language modes** enforcing strict JSON invariance and safety abstention (`INSUFFICIENT_INFO`).
> 3. **Visualize:** Audited class balance and safety abstention alignment in a live Visualize Collection.
> 4. **Tiny AutoScientist:** Co-optimized `Qwen/Qwen3.5-4B` LoRA training to run completely offline on Apple Silicon.
>
> Open weights, dataset, reproducible evaluation scripts, and an accessible local triage web demo are all released publicly on Hugging Face, Kaggle, and GitHub!
>
> #AdaptiveIntelligence #AdaptionLabs #HackCulture #OpenSourceAI #HealthcareAI #MultilingualAI #SmallLanguageModels
