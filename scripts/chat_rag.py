import torch
import pickle
import sentencepiece as spm
from models.gpt_like import GPT, GPTConfig
from scripts.retriever import BM25Retriever
from pathlib import Path

def load_model(device="cpu"):
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, config

def generate_answer(model, sp, prompt, max_tokens=64, device="cpu"):
    model.eval()
    input_ids = torch.tensor([sp.encode(prompt, out_type=int)], dtype=torch.long).to(device)
    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_tokens):
            logits, _ = model(generated)
            next_token = torch.argmax(logits[:, -1, :], dim=-1).unsqueeze(0)
            generated = torch.cat((generated, next_token), dim=1)
            if next_token.item() == sp.eos_id():
                break
    return sp.decode(generated[0].tolist())

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load("tokenizer/spm.model")

    # Load model
    model, _ = load_model(device)

    # Load retriever
    with open("retriever.pkl", "rb") as f:
        retriever: BM25Retriever = pickle.load(f)

    # Example chat
    query = "जन्म दर्ता गर्न कुन कागजात चाहिन्छ?"
    retrieved = retriever.query(query, k=3)

    print("🔍 Retrieved Contexts:")
    for i, (doc, score) in enumerate(retrieved, 1):
        print(f"[{i}] {doc[:150]}... (score={score:.2f})")

    # Construct prompt with top snippet(s)
    context_snippets = " ".join([doc for doc, _ in retrieved])
    prompt = f"Context: {context_snippets}\n\nQ: {query}\nA:"

    answer = generate_answer(model, sp, prompt, device=device)
    print("\n Model Answer:")
    print(answer)

if __name__ == "__main__":
    main()
