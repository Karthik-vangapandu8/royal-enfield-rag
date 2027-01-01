import json
from pathlib import Path
from pypdf import PdfReader

PDF_PATH = Path("data/A4_Brochure.pdf")
OUTPUT_PATH = Path("data/chunks.json")

# Structure-aware map of all 30 pages in A4_Brochure.pdf
PAGE_MAP = {
    1:  ("Royal Enfield Range", "cover"),
    2:  ("Royal Enfield Range", "about"),
    3:  ("Royal Enfield Range", "legacy"),
    4:  ("Bullet 500", "warranty"),
    5:  ("Bullet 500", "overview"),
    6:  ("Bullet 500", "specifications"),
    7:  ("Bullet 500", "accessories"),
    8:  ("Bullet Trials Works Replica", "warranty"),
    9:  ("Bullet Trials Works Replica", "overview"),
    10: ("Bullet Trials Works Replica", "specifications"),
    11: ("Bullet Trials Works Replica", "accessories"),
    12: ("Classic 500", "warranty"),
    13: ("Classic 500", "overview"),
    14: ("Classic 500", "specifications"),
    15: ("Classic 500", "accessories"),
    16: ("Himalayan", "warranty"),
    17: ("Himalayan", "overview"),
    18: ("Himalayan", "specifications"),
    19: ("Himalayan", "accessories"),
    20: ("Interceptor 650", "warranty"),
    21: ("Interceptor 650", "overview"),
    22: ("Interceptor 650", "specifications"),
    23: ("Interceptor 650", "accessories"),
    24: ("Continental GT 650", "warranty"),
    25: ("Continental GT 650", "overview"),
    26: ("Continental GT 650", "specifications"),
    27: ("Continental GT 650", "accessories"),
    28: ("Apparel & Merchandise", "cover"),
    29: ("Apparel & Merchandise", "apparel_catalog"),
    30: ("Apparel & Merchandise", "merchandise_catalog"),
}

def clean_text(text: str) -> str:
    """Collapse messy whitespace and extra blank lines from pypdf."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)

def build_chunks(pdf_path: Path) -> list[dict]:
    reader = PdfReader(pdf_path)
    chunks = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue

        model, section = PAGE_MAP.get(page_num, ("Unknown", "general"))

        # Contextual header baked right into the chunk text so embeddings never lose context
        contextual_text = (
            f"Model: {model} | Section: {section} | Page: {page_num}\n\n"
            f"{cleaned}"
        )

        chunks.append({
            "id": f"p{page_num:02d}_{model.lower().replace(' ', '_')}_{section}",
            "page": page_num,
            "model": model,
            "section": section,
            "char_count": len(contextual_text),
            "text": contextual_text,
        })

    return chunks

if __name__ == "__main__":
    chunks = build_chunks(PDF_PATH)
    OUTPUT_PATH.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    print(f"Saved {len(chunks)} structured chunks to {OUTPUT_PATH}")
    print("\n--- Sample Chunk (Page 6: Bullet 500 Specs) ---")
    for c in chunks:
        if c["page"] == 6:
            print(f"ID: {c['id']} | Chars: {c['char_count']}")
            print(c["text"][:400] + "...")