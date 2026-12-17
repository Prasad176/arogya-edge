"""Assemble a focused 20-page NHSRC clinical triage PDF for Adaption Forge."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter

NHSRC_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "nhsrc"
OUT_PDF = Path(__file__).resolve().parent.parent / "data" / "raw" / "nhsrc_triage_core.pdf"

# 20 highest-signal triage, red-flag, classification, and referral pages (1-indexed)
SELECTIONS = [
    ("pediatric_respiratory.pdf", [10, 14, 15, 21]),   # Neonatal sepsis, child danger signs, IMNCI table
    ("snake_bite.pdf", [19, 20, 57, 83]),              # Neurotoxic/vasculotoxic red flags, referral criteria
    ("hypertension.pdf", [37, 43, 46]),                # HTN crisis vs urgency, screening & referral
    ("diabetic_foot.pdf", [18, 19, 23]),               # Serious DFI findings, hospitalization, antibiotic rules
    ("major_trauma.pdf", [10, 12, 46]),                # Airway, coagulopathy, penetrating chest trauma
    ("dry_eye.pdf", [29]),                             # Ophthalmology referral triggers
    ("alcohol_dependence.pdf", [20, 23]),              # Complicated withdrawal & referral pathway
]


def main() -> None:
    writer = PdfWriter()
    for fname, pages in SELECTIONS:
        reader = PdfReader(str(NHSRC_DIR / fname))
        for p in pages:
            writer.add_page(reader.pages[p - 1])
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PDF.open("wb") as f:
        writer.write(f)
    verify = PdfReader(str(OUT_PDF))
    print(f"Created {OUT_PDF.name}: {len(verify.pages)} pages, {OUT_PDF.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
