# scripts/make_english_corpus.py
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
instr_file = DATA_DIR / "instructions.csv"
out_file = DATA_DIR / "english_corpus.txt"

def main():
    if not instr_file.exists():
        raise FileNotFoundError("data/instructions.csv not found. Please add it first.")

    df = pd.read_csv(instr_file)

    english_rows = df[df["lang"] == "EN"]
    english_texts = (
        english_rows["instruction"].dropna().tolist()
        + english_rows["answer"].dropna().tolist()
    )

    with open(out_file, "w", encoding="utf-8") as f:
        for line in english_texts:
            f.write(str(line).strip() + "\n")

    print(f"Wrote {len(english_texts)} English lines to {out_file}")

if __name__ == "__main__":
    main()
