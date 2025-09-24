import pandas as pd
import pickle
from scripts.retriever import BM25Retriever
from scripts.metrics import compute_f1, normalize_text

# Nepali digit map
NEPALI_DIGITS = "०१२३४५६७८९"
def normalize_numbers(text):
    for i, d in enumerate(NEPALI_DIGITS):
        text = text.replace(d, str(i))
    return text

def main():
    test_csv = "data/test_split.csv"
    with open("retriever.pkl", "rb") as f:
        retriever: BM25Retriever = pickle.load(f)

    df = pd.read_csv(test_csv)
    hits = 0

    for _, row in df.iterrows():
        q = normalize_numbers(str(row["instruction"]))
        gold = normalize_numbers(str(row["answer"]))
        retrieved = retriever.query(q, k=3)
        docs = [doc for doc, _ in retrieved]

        # Debug print
        print("\n🔎 Query:", q)
        print("Gold Answer:", gold)
        for i, doc in enumerate(docs, 1):
            print(f"[{i}] {doc[:120]}...")

        # Fuzzy match: check if gold overlaps with any retrieved doc
        if any(compute_f1(gold, doc) > 0.5 for doc in docs):
            hits += 1

    recall_at3 = 100.0 * hits / len(df)
    print(f"\n Recall@3 (F1>0.5 overlap): {recall_at3:.2f}%")

if __name__ == "__main__":
    main()
