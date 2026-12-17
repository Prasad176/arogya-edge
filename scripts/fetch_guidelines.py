"""Download official NHSRC India Standard Treatment Guideline (STG) PDFs for ArogyaPulse."""
from pathlib import Path
from urllib.parse import quote
import requests
from pypdf import PdfReader

BASE_URL = "https://qps.nhsrcindia.org"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "nhsrc"

PDF_PATHS = [
    ("hypertension.pdf", "/sites/default/files/2021-05/Hypertension_1.pdf"),
    ("major_trauma.pdf", "/sites/default/files/2021-05/Major Trauma.pdf"),
    ("snake_bite.pdf", "/sites/default/files/2021-05/Management of Snake Bite.pdf"),
    ("pediatric_respiratory.pdf", "/sites/default/files/2021-05/Management of common Respiratory Infections in Children in India.pdf"),
    ("jaundice.pdf", "/sites/default/files/2021-05/Jaundice.pdf"),
    ("newborn_jaundice.pdf", "/sites/default/files/2021-05/Management Of Jaundice In New Borns_0.pdf"),
    ("diabetic_foot.pdf", "/sites/default/files/2021-05/The Diabetic Foot_1.pdf"),
    ("sinusitis_adults.pdf", "/sites/default/files/2021-05/Management Of Sinusitis In Adults.pdf"),
    ("joint_pain.pdf", "/sites/default/files/2021-05/Approach To Joint Pain.pdf"),
    ("osteoarthritis_knee.pdf", "/sites/default/files/2021-05/Osteoarthritis Knee.pdf"),
    ("low_birth_weight_feeding.pdf", "/sites/default/files/2021-05/Optimal Feeding of Low Birth Weight Infants.pdf"),
    ("alcohol_dependence.pdf", "/sites/default/files/2021-05/Management of Alcohol Dependence.pdf"),
    ("dry_eye.pdf", "/sites/default/files/2021-05/Management of Dry Eye Disease in India.pdf"),
    ("recurrent_abortion.pdf", "/sites/default/files/2021-05/Management of Recurrent Spontaneous Abortion_0.pdf"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_pages = 0
    for local_name, remote_path in PDF_PATHS:
        url = BASE_URL + quote(remote_path)
        dest = OUT_DIR / local_name
        if not dest.exists() or dest.stat().st_size < 1024:
            resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        reader = PdfReader(str(dest))
        n_pages = len(reader.pages)
        total_pages += n_pages
        print(f"{local_name:30s} {dest.stat().st_size/1024:8.1f} KB  {n_pages:4d} pages")
    print(f"TOTAL: {len(PDF_PATHS)} PDFs, {total_pages} pages")


if __name__ == "__main__":
    main()
