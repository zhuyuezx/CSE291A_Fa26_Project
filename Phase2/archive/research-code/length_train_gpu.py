"""Standalone cloud trainer for the fine-tuned MiniLM length predictor.

Reads the dataset from length_dataset_export.py. For each of the four folds it
trains on every row whose fold differs (including fold -1 extra labels) and
predicts the held-out fold's EC2-measured rows. Same model and settings as
length_finetune_screen.py (MiniLM-L6, mean pooling, linear head, smooth-L1 on
standardized log1p length, AdamW 5e-5, batch 16, max length 256). Writes
out-of-fold log1p predictions for the 1,000 evaluation IDs.
"""

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Regressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, batch):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return self.head((hidden * mask).sum(1) / mask.sum(1)).squeeze(-1)


def run_fold(tok, texts, y, test_texts, epochs, seed, device):
    torch.manual_seed(seed)
    model = Regressor().to(device)
    mu, sd = float(np.mean(y)), float(np.std(y))
    target = torch.tensor((np.asarray(y) - mu) / sd, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(texts))
        for start in range(0, len(order), 16):
            idx = order[start:start + 16]
            batch = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                        return_tensors="pt").to(device)
            loss = torch.nn.functional.smooth_l1_loss(model(batch), target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(test_texts), 64):
            batch = tok(test_texts[start:start + 64], padding=True, truncation=True, max_length=256,
                        return_tensors="pt").to(device)
            out.append(model(batch).float().cpu().numpy())
    return np.concatenate(out) * sd + mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    a = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = json.load(open(a.data, encoding="utf-8"))["rows"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    preds, started = {}, time.time()
    for fold in range(4):
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold]
        p = run_fold(tok, [r["text"] for r in train], [r["y"] for r in train],
                     [r["text"] for r in test], a.epochs, 7 + fold, device)
        preds.update({r["id"]: float(v) for r, v in zip(test, p)})
        print(f"fold {fold}: train {len(train)} test {len(test)} elapsed {time.time() - started:.0f}s",
              flush=True)
    json.dump({"device": device, "epochs": a.epochs, "train_rows_total": len(rows),
               "predictions_log1p": preds}, open(a.out, "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
