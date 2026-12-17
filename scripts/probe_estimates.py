"""Probe Adaption credit estimates (estimate=True) without spending credits."""
import os
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

# Clean up the earlier Forge probe dataset
try:
    client.datasets.delete("492a25e9-4dcf-4266-a4dd-d3daa13755b4")
    print("Deleted probe dataset.")
except Exception as e:
    print("Delete note:", e)

# 1. Estimate Invent a Dataset (1000 rows, India clinical triage)
inv_est = client.datasets.invent(
    name="arogya_invent_probe",
    rows=1000,
    training_type="instruction_dataset",
    dataset_prompt=(
        "Multilingual primary-care clinical triage and structured JSON SOAP support grounded in "
        "WHO and ICMR Standard Treatment Workflows across emergency red flags, urgent care, routine care, "
        "and insufficient-information safety abstention cases."
    ),
    estimate=True,
)
print("INVENT EST (1000 rows):", inv_est.model_dump())

# 2. Check AutoScientist hyperparams recommendation for Qwen/Qwen3.5-4B and Qwen/Qwen3.5-2B
for m in ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B"]:
    try:
        hp = client.autoscientist.recommend_hyperparams(model=m, dataset_rows=2000, training_method="instruction")
        print(f"HYPERPARAMS {m}:", hp.model_dump())
    except Exception as e:
        print(f"HYPERPARAMS {m} err:", e)
