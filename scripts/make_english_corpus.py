import pandas as pd

# Load new QA dataset
df = pd.read_csv("data/qa_dataset.csv")

# Collect both instructions (questions) and answers
lines = []

for _, row in df.iterrows():
    q = str(row["instruction"]).strip()
    a = str(row["answer"]).strip()
    lines.append(q)
    lines.append(a)

# Save into a plain text corpus file
with open("data/corpus.txt", "w", encoding="utf-8") as f:
    for line in lines:
        f.write(line + "\n")

print(f"✅ Corpus saved to data/corpus.txt with {len(lines)} lines")
