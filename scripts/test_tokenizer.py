# tests/test_tokenizer.py
import sentencepiece as spm
from pathlib import Path

def test_tokenizer_roundtrip():
    model = Path("tokenizer/spm.model")
    assert model.exists(), "tokenizer/spm.model missing"
    sp = spm.SentencePieceProcessor()
    sp.load(str(model))

    examples = [
        "नेपाल सरकार वडा कार्यालय",
        "How do I apply for a birth certificate?",
        "१२३४५६७८९०",
    ]
    for s in examples:
        ids = sp.encode(s, out_type=int)
        back = sp.decode(ids)
        assert s.strip() == back.strip()
