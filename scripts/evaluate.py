import torch
import pandas as pd
import sentencepiece as spm
from models.gpt_like import GPT, GPTConfig
from scripts.metrics import compute_em, compute_f1
from pathlib import Path


def generate_answer(model, sp, question, max_tokens=50, device="cpu"):
    model.eval()
    input_ids = torch.tensor([sp.encode(question, out_type=int)], dtype=torch.long).to(device)
    generated = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(generated)
            next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(0)
            generated = torch.cat((generated, next_token), dim=1)
            if next_token.item() == sp.eos_id():
                break

    decoded = sp.decode(generated[0].tolist())
    # remove the question prefix ("Q: ... A:") if it repeats
    if "A:" in decoded:
        decoded = decoded.split("A:", 1)[-1].strip()
    return decoded


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp_model = "tokenizer/spm.model"
    ckpt_path = "checkpoints/best_model.pt"
    test_csv = "data/test_split.csv"

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(sp_model)

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from {ckpt_path} (val_loss={ckpt['val_loss']:.4f})")

    # Load test set
    df = pd.read_csv(test_csv)

    em_scores, f1_scores = [], []
    for _, row in df.iterrows():
        question = f"Q: {row['instruction']} A:"
        gold = str(row["answer"])
        pred = generate_answer(model, sp, question, max_tokens=64, device=device)
        em_scores.append(compute_em(pred, gold))
        f1_scores.append(compute_f1(pred, gold))

    em = 100.0 * sum(em_scores) / len(em_scores)
    f1 = 100.0 * sum(f1_scores) / len(f1_scores)

    print(f"Evaluation on {len(df)} test samples")
    print(f"Exact Match (EM): {em:.2f}")
    print(f"F1: {f1:.2f}")


if __name__ == "__main__":
    main()
