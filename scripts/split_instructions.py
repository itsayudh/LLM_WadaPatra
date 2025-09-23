# scripts/split_instructions.py
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
IN_FILE = DATA_DIR / "instructions.csv"

TRAIN_OUT = DATA_DIR / "train_split.csv"
VAL_OUT   = DATA_DIR / "val_split.csv"
TEST_OUT  = DATA_DIR / "test_split.csv"

def main():
    if not IN_FILE.exists():
        raise SystemExit("Error: data/instructions.csv not found.")

    df = pd.read_csv(IN_FILE)

    # 80% train, 20% temp
    train, temp = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)

    # Split temp into 10% val, 10% test
    val, test = train_test_split(temp, test_size=0.5, random_state=42, shuffle=True)

    train.to_csv(TRAIN_OUT, index=False)
    val.to_csv(VAL_OUT, index=False)
    test.to_csv(TEST_OUT, index=False)

    print(f"✅ Split completed:")
    print(f"   Train: {len(train)} samples -> {TRAIN_OUT}")
    print(f"   Val:   {len(val)} samples   -> {VAL_OUT}")
    print(f"   Test:  {len(test)} samples  -> {TEST_OUT}")

if __name__ == "__main__":
    main()
