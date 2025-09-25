import torch
import torch.nn.functional as F
import pandas as pd
import sentencepiece as spm
from pathlib import Path

from models.gpt_like import GPT, GPTConfig
from scripts.metrics import compute_em, compute_f1


# ---------------- Helper: top-k / top-p ----------------
def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-1e9):
    logits = logits.clone()

    if top_k > 0:
        topk_vals, _ = torch.topk(logits, top_k)
        min_topk = topk_vals[-1]
        logits[logits < min_topk] = filter_value

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            0, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = filter_value

    return logits


# ---------------- Generate Answer ----------------
def generate_answer(
    model,
    sp,
    question,
    max_tokens=64,
    device="cpu",
    temperature=0.9,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
):
    """Generate structured answer with fallback."""

    prompt = f"""
Answer the following citizen charter question.

Always reply in this exact format:
Documents: ...
Fee: ...
Processing time: ...
Responsible office: ...
If you don’t know, reply: "मलाई थाहा छैन।"

Q: {question}
A:
"""

    input_ids = torch.tensor([sp.encode(prompt, out_type=int)], dtype=torch.long).to(device)
    generated = input_ids.clone()
    input_len = generated.size(1)

    def has_repeat_ngram(generated_ids, n):
        if n <= 0:
            return False
        seq = generated_ids.tolist()
        if len(seq) < n * 2:
            return False
        last = tuple(seq[-n:])
        prev = [tuple(seq[i : i + n]) for i in range(len(seq) - n)]
        return last in prev

    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(generated)  # [1, T, V]
            next_logits = logits[:, -1, :].squeeze(0)  # [V]

            # repetition penalty
            if repetition_penalty != 1.0:
                seen = set(generated[0].tolist())
                for t in seen:
                    next_logits[t] = next_logits[t] / repetition_penalty

            # top-k / top-p
            filtered_logits = top_k_top_p_filtering(next_logits, top_k=top_k, top_p=top_p)
            filtered_logits = filtered_logits / max(1e-8, temperature)
            probs = F.softmax(filtered_logits, dim=-1)

            # sample token
            next_token = torch.multinomial(probs, num_samples=1).view(1, 1)  # [1,1]

            # block repeated ngrams
            gen_candidate = torch.cat([generated, next_token], dim=1)[0]
            if no_repeat_ngram_size > 0 and has_repeat_ngram(gen_candidate, no_repeat_ngram_size):
                sorted_idx = torch.argsort(probs, descending=True)
                for idx in sorted_idx:
                    cand = torch.cat([generated, idx.view(1, 1).to(device)], dim=1)[0]
                    if not has_repeat_ngram(cand, no_repeat_ngram_size):
                        next_token = idx.view(1, 1).to(device)  # ensure [1,1]
                        break

            generated = torch.cat((generated, next_token), dim=1)

            if next_token.item() == sp.eos_id():
                break

            # break on repeated tokens
            if generated.size(1) - input_len > 5:
                last_ids = generated[0, -4:].tolist()
                if len(set(last_ids)) == 1:
                    break

    out_ids = generated[0, input_len:].tolist()
    if len(out_ids) == 0:
        return "मलाई थाहा छैन।"

    decoded = sp.decode(out_ids)
    decoded = " ".join(decoded.split())

    # Ensure structured or fallback
    if not any(key in decoded for key in ["Documents", "Fee", "Processing time", "Responsible office",
                                          "कागजात", "शुल्क", "प्रक्रिया समय", "जिम्मेवार कार्यालय"]):
        return "मलाई थाहा छैन।"

    return decoded.strip()


# ---------------- Main Evaluation ----------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp_model = "tokenizer/spm.model"
    ckpt_path = "checkpoints/best_model.pt"
    test_csv = "data/test_split.csv"

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(sp_model)
    vocab_size = sp.get_piece_size()

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"✅ Loaded checkpoint from {ckpt_path} (val_loss={ckpt['val_loss']:.4f})")
    print(f"✅ Tokenizer vocab size: {vocab_size}")

    # Load test set
    df = pd.read_csv(test_csv)

    em_scores, f1_scores = [], []
    for _, row in df.iterrows():
        question = str(row["instruction"])
        gold = str(row["answer"])
        pred = generate_answer(model, sp, question, max_tokens=64, device=device)
        em_scores.append(compute_em(pred, gold))
        f1_scores.append(compute_f1(pred, gold))

    em = 100.0 * sum(em_scores) / len(em_scores)
    f1 = 100.0 * sum(f1_scores) / len(f1_scores)

    print(f"📊 Evaluation on {len(df)} test samples")
    print(f"Exact Match (EM): {em:.2f}")
    print(f"F1: {f1:.2f}")


if __name__ == "__main__":
    main()
