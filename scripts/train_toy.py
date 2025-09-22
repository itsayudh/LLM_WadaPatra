import torch
from models.gpt_like import GPT, GPTConfig

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = GPTConfig(vocab_size=1037, n_layer=2, n_head=2, d_model=128, d_ff=512, block_size=64)
    model = GPT(config).to(device)
    print("Params:", sum(p.numel() for p in model.parameters()))

    # toy data: just learn to predict "1 2 3 4" -> "2 3 4 5"
    x = torch.tensor([[1,2,3,4]], dtype=torch.long).to(device)
    y = torch.tensor([[2,3,4,5]], dtype=torch.long).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(200):
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}")

    # test: does it predict next token?
    logits, _ = model(x)
    preds = torch.argmax(logits, dim=-1)
    print("input :", x)
    print("preds :", preds)

if __name__ == "__main__":
    main()
