# scripts/extract_and_clean_pdf.py
import os
import re
import unicodedata
from pathlib import Path

try:
    # prefer PyPDF2; if not installed, user will install via requirements
    from PyPDF2 import PdfReader
except Exception as e:
    raise SystemExit("PyPDF2 required. Install via pip install PyPDF2") from e

DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PDF = DATA_DIR / "ward patra.pdf"
OUT_TXT = DATA_DIR / "charter_corpus.txt"

def clean_text(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", s)
    # remove multiple linebreaks and collapse whitespace
    s = re.sub(r"\r\n?", "\n", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = s.strip()
    return s

def extract_pdf(input_pdf: Path) -> str:
    reader = PdfReader(str(input_pdf))
    out_lines = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            cleaned = clean_text(text)
            if cleaned:
                # add page boundary marker to help later chunking if desired
                out_lines.append(cleaned)
    return "\n\n".join(out_lines)

def main():
    if not INPUT_PDF.exists():
        print(f"ERROR: PDF not found at {INPUT_PDF}. Put ward_patra.pdf there and re-run.")
        return
    print("Extracting text from PDF...")
    text = extract_pdf(INPUT_PDF)
    if not text.strip():
        print("Warning: extracted text is empty.")
    OUT_TXT.write_text(text, encoding="utf-8")
    size_kb = OUT_TXT.stat().st_size / 1024
    print(f"Wrote cleaned corpus to {OUT_TXT} ({size_kb:.1f} KB)")

if __name__ == "__main__":
    main()
