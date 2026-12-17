"""Upload balanced 400-row seed JSONL and 20-page NHSRC Forge PDF to Adaption (no paid launch)."""
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])

SEED_JSONL = ROOT / "data" / "processed" / "arogya_seed_train.jsonl"
FORGE_PDF = ROOT / "data" / "raw" / "nhsrc_triage_core.pdf"

# Clean up older 202-row draft if present
try:
    client.datasets.delete("12d56ed4-f4d1-47b3-aa02-bc9cc4696792")
except Exception:
    pass

print("Uploading 400-row balanced seed JSONL...")
up_seed = client.datasets.upload_file(SEED_JSONL, name="arogya_edge_seed_400_balanced")
seed_id = up_seed.dataset_id
for _ in range(30):
    st = client.datasets.get_status(seed_id)
    if st.status in ("failed", "cancelled"):
        raise RuntimeError(f"Seed upload failed: {st.model_dump()}")
    if st.row_count is not None:
        print(f"Seed ready: {seed_id} ({st.row_count} rows, status={st.status})")
        break
    time.sleep(2)

print("Uploading 20-page NHSRC core PDF for Forge...")
up_pdf = client.datasets.upload_file(FORGE_PDF, name="arogya_nhsrc_forge_20p")
pdf_id = up_pdf.dataset_id
forge_quote = None
for _ in range(25):
    q = client.datasets.get_preprocessing_credits(pdf_id).model_dump()
    if q.get("is_final") or q.get("isFinal"):
        forge_quote = q
        print(f"Forge PDF ready: {pdf_id} (pages={q.get('total_pages')}, cost={q.get('extraction_cost')} credits)")
        break
    time.sleep(2)

out = {"seed_id": seed_id, "pdf_id": pdf_id, "forge_quote": forge_quote}
(ROOT / "data" / "processed" / "adaption_ids.json").write_text(json.dumps(out, indent=2, default=str))
