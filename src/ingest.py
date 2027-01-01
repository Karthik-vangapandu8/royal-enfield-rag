from pathlib import Path
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "A4_Brochure.pdf"

def inspect_pdf(pdf_path: Path, sample_pages: list[int]):
    reader = PdfReader(pdf_path)
    print(f"Total pages: {len(reader.pages)}\n")

    for page_num in sample_pages:
        text = reader.pages[page_num - 1].extract_text() or ""
        print(f"{'=' * 60}")
        print(f"PAGE {page_num} ({len(text)} chars)")
        print(f"{'=' * 60}")
        print(text[:1200])
        print()

if __name__ == "__main__":
    # Inspect: Page 3 (Legacy), Page 6 (Bullet 500 Specs), Page 26 (Continental GT 650 Specs)
    inspect_pdf(PDF_PATH, sample_pages=[3, 6, 26])