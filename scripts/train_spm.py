# scripts/train_spm.py
import sentencepiece as spm
from pathlib import Path

DATA_DIR = Path("data")
TOKEN_DIR = Path("tokenizer")
TOKEN_DIR.mkdir(parents=True, exist_ok=True)

INPUT = DATA_DIR / "charter_corpus_bilingual.txt"
MODEL_PREFIX = TOKEN_DIR / "spm"
VOCAB_SIZE = 1037 # you can reduce to e.g., 8000 for smaller models

if not INPUT.exists():
    raise SystemExit("Error: data/charter_corpus.txt not found. Run extract_and_clean_pdf.py first.")

print("Training SentencePiece model...")
spm.SentencePieceTrainer.Train(
    f"--input={str(INPUT)} --model_prefix={str(MODEL_PREFIX)} --vocab_size={VOCAB_SIZE} "
    f"--character_coverage=0.9995 --model_type=unigram --pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3"
)
print(f"Trained tokenizer at {str(MODEL_PREFIX)}.model and .vocab")
