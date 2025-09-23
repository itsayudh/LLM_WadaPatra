import torch
from torch.utils.data import DataLoader
from models.gpt_like import GPT, GPTConfig
from scripts.dataset import CharterDataset, collate_batch
from pathlib import Path


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Hyperparams
    block_size = 512
    batch_size = 8
    lr = 3e-4
    max_epochs = 10  # train longer later
    vocab_size = 1037  # match tokenizer vocab
    pad_id = 0
    train_csv = "data/train_split.csv"
    val_csv = "data/val_split.csv"
    sp_model = "tokenizer/spm.model"

    # Checkpoint dir
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    # Model
    config = GPTConfig(
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        d_model=256,
        d_ff=1024,
        block_size=block_size,
        pad_id=pad_id,
    )
    model = GPT(config).to(device)
    print("Params:", sum(p.numel() for p in model.parameters()))

    # Data
    train_ds = CharterDataset(train_csv, sp_model, block_size)
    val_ds = CharterDataset(val_csv, sp_model, block_size)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        collate_fn=collate_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_batch
    )

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * max_epochs
    )

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(max_epochs):
        model.train()
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step % 20 == 0:
                print(f"Epoch {epoch} Step {step} Loss {loss.item():.4f}")

        # Validation perplexity
        model.eval()
        total_loss, count = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                total_loss += loss.item() * x.size(0)
                count += x.size(0)

        if count > 0:
            avg_loss = total_loss / count
            ppl = torch.exp(torch.tensor(avg_loss))
            print(f"Validation Loss: {avg_loss:.4f}, Perplexity: {ppl:.2f}")

            # Save checkpoint if best
            if avg_loss < best_val_loss:
                best_val_loss = avg_loss
                ckpt_path = ckpt_dir / "best_model.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": avg_loss,
                    "config": vars(config),
                }, ckpt_path)
                print(f"✅ Saved new best model checkpoint to {ckpt_path}")
        else:
            print("⚠️ No validation samples available — skipping validation this epoch.")


if __name__ == "__main__":
    main()
