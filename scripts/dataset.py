import torch
from torch.utils.data import Dataset
import sentencepiece as spm
import pandas as pd


class CharterDataset(Dataset):
    def __init__(self, csv_file, sp_model, block_size=512):
        self.data = pd.read_csv(csv_file)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_model)
        self.block_size = block_size
        self.samples = []
        self._prepare()

    def _prepare(self):
        for _, row in self.data.iterrows():
            # format as "Q: ... A: ..."
            text = f"Q: {row['instruction']} A: {row['answer']}"
            ids = self.sp.encode(text, out_type=int)
            # clip to block_size
            if len(ids) > self.block_size:
                ids = ids[: self.block_size]
            self.samples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        return x[:-1], x[1:]   # input ids, target ids


def collate_batch(batch, pad_id=0):
    """
    Pads variable-length sequences in a batch to the same length.
    """
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)

    x_padded = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y_padded = torch.full((len(ys), max_len), pad_id, dtype=torch.long)

    for i in range(len(xs)):
        x_padded[i, : xs[i].size(0)] = xs[i]
        y_padded[i, : ys[i].size(0)] = ys[i]

    return x_padded, y_padded
