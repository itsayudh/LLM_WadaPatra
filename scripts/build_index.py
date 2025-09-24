from pathlib import Path
from scripts.retriever import BM25Retriever
import re

# Nepali digit map
NEPALI_DIGITS = "०१२३४५६७८९"
def normalize_numbers(text):
    for i, d in enumerate(NEPALI_DIGITS):
        text = text.replace(d, str(i))
    return text

def main():
    corpus_file = Path("data/charter_corpus.txt")
    if not corpus_file.exists():
        raise SystemExit("Corpus file not found. Run extract_and_clean_pdf.py first.")

    # Read and normalize corpus
    with open(corpus_file, "r", encoding="utf-8") as f:
        text = f.read()

    text = normalize_numbers(text)

    # Split into shorter chunks by sentence boundaries
    docs = re.split(r"[।.]\s*", text)
    docs = [d.strip() for d in docs if d.strip()]

    print(f"Preparing BM25 index with {len(docs)} chunks...")

    retriever = BM25Retriever(docs)

    # Save retriever object
    import pickle
    out_file = Path("retriever.pkl")
    with open(out_file, "wb") as f:
        pickle.dump(retriever, f)

    print(f"✅ Saved BM25 index with {len(docs)} documents to {out_file}")

if __name__ == "__main__":
    main()
