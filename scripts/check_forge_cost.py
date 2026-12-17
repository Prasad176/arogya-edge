"""Check Adaption Forge credit quote without launching a paid job."""
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

sample_pdf = Path(__file__).resolve().parent.parent / "data" / "raw" / "nhsrc" / "sinusitis_adults.pdf"
print("Uploading:", sample_pdf.name)
up = client.datasets.upload_file(sample_pdf, name="arogya_forge_cost_probe")
print("Uploaded dataset_id:", up.dataset_id)

for _ in range(20):
    quote = client.datasets.get_preprocessing_credits(up.dataset_id)
    d = quote.model_dump()
    print("Quote:", d)
    if d.get("is_final") or d.get("isFinal"):
        break
    time.sleep(2)
