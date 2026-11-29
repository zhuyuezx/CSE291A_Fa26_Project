"""Train-only screen: fine-tune a small encoder to predict output length.

Same four request-ID folds as the routing screens. Input text carries the
class and output cap so the model can condition on them. Target is
log1p(output tokens) (EC2 median for measured IDs; optional extra labels from
local greedy generation with the identical model file, added to the training
side only). Reports held-out MAE of log output and of log service time.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.modules["pyarrow"] = None
from sklearn.linear_model import RidgeCV  # noqa: E402

from dispatch_policy_learning import service_prior  # noqa: E402
from fit_queue_prior import predicted_output, read_pool  # noqa: E402
from length_predictor_screen import prompt_text, service_errors  # noqa: E402
from online_experiment import write_json  # noqa: E402
from representative_tail_screen import load_all  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WORKERS = ("C1", "C2", "C3")


def text_of(item):
    return f"class {item['cls']} | cap {item['max_tokens']} | {prompt_text(item)}"


class Regressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(MODEL)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, batch):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return self.head(pooled).squeeze(-1)


def train_predict(train_texts, train_y, test_texts, epochs, seed):
    from transformers import AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Regressor()
    mu, sd = float(np.mean(train_y)), float(np.std(train_y))
    target = torch.tensor((np.asarray(train_y) - mu) / sd, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=.01)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train_texts))
        for start in range(0, len(order), 16):
            idx = order[start:start + 16]
            batch = tok([train_texts[i] for i in idx], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            loss = torch.nn.functional.smooth_l1_loss(model(batch), target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(test_texts), 32):
            batch = tok(test_texts[start:start + 32], padding=True, truncation=True,
                        max_length=256, return_tensors="pt")
            out.append(model(batch).numpy())
    return np.concatenate(out) * sd + mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("old-measurements", "new-plan", "new-root", "data", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--extra-labels", type=Path, action="append", default=[])
    parser.add_argument("--extra-prompts", type=Path, action="append", default=[],
                        help="prompts.jsonl files holding text for extension labels")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    samples, folds, hardware, metadata = load_all(a.old_measurements, a.new_plan, a.new_root, a.data)
    pool = read_pool(a.data, "train")
    for path in a.extra_prompts:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            pool.setdefault(row["id"], row)
    extra = {}
    for path in a.extra_labels:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] not in samples and row["id"] in pool:
                extra[row["id"]] = row["output_tokens"]
    keys = sorted(samples)
    y = np.log1p([np.median([samples[k][w]["output_tokens"] for w in WORKERS]) for k in keys])
    caps = np.asarray([metadata[k]["max_tokens"] for k in keys], float)
    index = {k: i for i, k in enumerate(keys)}
    pred_ft = np.empty(len(keys))
    pred_ridge = np.empty(len(keys))
    for fold, held in enumerate(folds):
        test = [index[k] for k in sorted(held)]
        train = [index[k] for k in keys if k not in held]
        texts = [text_of(metadata[keys[i]]) for i in train] + [text_of(pool[k]) for k in extra]
        target = list(y[train]) + [math.log1p(v) for v in extra.values()]
        pred_ft[test] = train_predict(texts, target, [text_of(metadata[keys[i]]) for i in test],
                                      a.epochs, 7 + fold)
        prior = service_prior({keys[i] for i in train}, metadata, samples, hardware, "ridge")
        pred_ridge[test] = [math.log1p(predicted_output(prior, metadata[keys[i]],
                                                        metadata[keys[i]]["max_tokens"]))
                            for i in test]
        print("fold", fold, "done", flush=True)
    chat = np.asarray([metadata[k]["cls"] == "chat" for k in keys])
    summary = {"extra_labels": len(extra), "epochs": a.epochs}
    for name, p in (("ridge_current", pred_ridge), ("minilm_finetune", pred_ft),
                    ("blend_half", .5 * pred_ridge + .5 * pred_ft)):
        L = np.clip(np.expm1(p), 1, caps)
        lp = np.log1p(L)
        summary[name] = {"mae_log_output": round(float(np.mean(np.abs(lp - y))), 3),
                         "chat_mae_log_output": round(float(np.mean(np.abs(lp[chat] - y[chat]))), 3),
                         "mae_log_service": round(service_errors(keys, L, samples, metadata, hardware), 3)}
    write_json(a.out, {"interpretation": "Train-only four-fold fine-tuned length predictor screen",
                       "summary": summary, "predictions_log1p": {k: float(pred_ft[i]) for k, i in index.items()}})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
