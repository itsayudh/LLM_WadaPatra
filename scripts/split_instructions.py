# scripts/split_instructions.py
import csv
import random
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("data")
IN_FILE = DATA_DIR / "instructions.csv"
TRAIN_OUT = DATA_DIR / "train_split.csv"
VAL_OUT = DATA_DIR / "val_split.csv"
TEST_OUT = DATA_DIR / "test_split.csv"

RANDOM_SEED = 12345

if not IN_FILE.exists():
    raise SystemExit("Error: data/instructions.csv not found.")

# read and group by doc_id
docs = defaultdict(list)
with IN_FILE.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    for r in rows:
        docs[r["doc_id"]].append(r)

doc_ids = list(docs.keys())
random.Random(RANDOM_SEED).shuffle(doc_ids)

n = len(doc_ids)
n_train = int(n * 0.8)
n_val = int(n * 0.1)
train_ids = set(doc_ids[:n_train])
val_ids = set(doc_ids[n_train:n_train + n_val])
test_ids = set(doc_ids[n_train + n_val:])

def write_rows(path, selected_ids):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id","instruction","answer","lang"])
        writer.writeheader()
        for did in selected_ids:
            for r in docs[did]:
                writer.writerow(r)

write_rows(TRAIN_OUT, train_ids)
write_rows(VAL_OUT, val_ids)
write_rows(TEST_OUT, test_ids)

print(f"Wrote {TRAIN_OUT}, {VAL_OUT}, {TEST_OUT}")
