# HackCulture Submission Notes

- **Theme:** `Build, Customize & Release Your Model`
- **Problem Statement:** `Build, Customize & Release Your Model`
- **Project Title:** `ArogyaEdge-4B: Offline Multilingual Clinical Triage SLM`
- **Additional URL:** `https://arogyaedge-nhsrc-multilingual-clinical-triage-corpus.adaptionlabs.app/`

*(Final metrics, Hugging Face model link, Kaggle model link, and GitHub link will be filled in right after v2 evaluation & model upload.)*

## LinkedIn Post Draft

Built **ArogyaEdge-4B**, an offline clinical triage model tuned on `Qwen/Qwen3.5-4B` for the Adaptive Intelligence Challenge by @Adaption and @HackCulture.

When testing the base 4B model on primary-care triage cases across English, Hinglish, Hindi, Telugu, Tamil, and Bengali, three issues showed up quickly: it tried to answer 95% of incomplete/unsafe dosing prompts instead of abstaining, confused NHSRC urgency thresholds (like Hypertensive Urgency vs. Emergency and non-severe pediatric pneumonia), and broke JSON formatting past 256 tokens.

How I built it on Adaption:
- **Forge:** Pulled 20 core triage and referral pages from official Government of India NHSRC Standard Treatment Guidelines into structured training context.
- **Adaptive Data + Blueprint + Expand:** Created a 3,619-row balanced corpus across 7 Indian language modes with strict JSON keys and mandatory safety abstention (`INSUFFICIENT_INFO`).
- **Visualize:** Checked class balance and abstention alignment in a live Visualize dashboard.
- **Tiny AutoScientist:** Tuned `Qwen/Qwen3.5-4B` LoRA (`all-linear`, `r=32`, `4` epochs) and benchmarked everything locally on Apple Silicon.

Open weights, dataset, eval scripts, and a local triage UI are up on Hugging Face, Kaggle, and GitHub. Links in comments.

#AdaptiveIntelligence #Adaption #HackCulture #OpenWeights #ClinicalNLP
