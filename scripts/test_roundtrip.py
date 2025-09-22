# scripts/test_roundtrip.py
import sentencepiece as spm
from pathlib import Path

MODEL = Path("tokenizer/spm.model")
if not MODEL.exists():
    raise SystemExit("Error: tokenizer/spm.model not found. Run scripts/train_spm.py first.")

sp = spm.SentencePieceProcessor()
sp.load(str(MODEL))

examples = [
    "नेपाल सरकार वडा कार्यालय",
    "How do I apply for a birth certificate?",
    "What is the processing time for Birth Certificate?",
    "१२३४५६७८९०",  # Nepali numerals
    "नागरिकता प्रमाणपत्र र अस्पतालको सर्टिफिकेट" 
]

print("Round-trip tests (original -> decoded) and OK check:")
for s in examples:
    ids = sp.encode(s, out_type=int)
    back = sp.decode(ids)
    ok = s.strip() == back.strip()
    print(f"ORIG: {s}\nDECO: {back}\nOK: {ok}\n---")
