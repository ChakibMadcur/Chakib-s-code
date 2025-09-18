# Fine-tune DistilBERT so cosine(e1,e2) matches human similarity score in [0,1]
import os, math, random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from scipy.stats import spearmanr

# ---- Seeds -------------------------------------------------------------------
random.seed(0); np.random.seed(0); torch.manual_seed(0)

# ---- Paths & hyperparams -----------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(SCRIPT_DIR, "embedding_training_pairs.jsonl")
MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 16
MAX_LEN    = 64
LR         = 5e-5
EPOCHS     = 3
OUT_DIR    = os.path.join(SCRIPT_DIR, "distilbert-embed-ft")

# (Optional) peek to verify JSONL is found
peek = load_dataset("json", data_files=DATA_PATH)
print(peek)
print(peek["train"][0])  # quick first-row sanity check

# ---- Device ------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---- Load and split dataset --------------------------------------------------
raw = load_dataset("json", data_files=DATA_PATH)["train"]  # one HF split with 'split' col
splits = {s: raw.filter(lambda ex, s=s: ex["split"] == s) for s in ["train", "dev", "test"]}
dataset = DatasetDict(splits)
for k, v in dataset.items():
    print(k, len(v))

# ---- Tokenizer & encode pairs ------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_pair(batch):
    e1 = tok(batch["text1"], padding="max_length", truncation=True, max_length=MAX_LEN)
    e2 = tok(batch["text2"], padding="max_length", truncation=True, max_length=MAX_LEN)
    return {
        "input_ids_1": e1["input_ids"],
        "attention_mask_1": e1["attention_mask"],
        "input_ids_2": e2["input_ids"],
        "attention_mask_2": e2["attention_mask"],
        "score": batch["score"],
    }

encoded = dataset.map(tokenize_pair, batched=True, remove_columns=dataset["train"].column_names)

def collate_fn(features):
    to_long = lambda x: torch.tensor(x, dtype=torch.long)
    b = {
        "input_ids_1":       to_long([f["input_ids_1"] for f in features]),
        "attention_mask_1":  to_long([f["attention_mask_1"] for f in features]),
        "input_ids_2":       to_long([f["input_ids_2"] for f in features]),
        "attention_mask_2":  to_long([f["attention_mask_2"] for f in features]),
        "score": torch.tensor([f["score"] for f in features], dtype=torch.float),
    }
    return b

dl_train = DataLoader(encoded["train"], batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
dl_dev   = DataLoader(encoded["dev"],   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
dl_test  = DataLoader(encoded["test"],  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ---- Model -------------------------------------------------------------------
class Embedder(nn.Module):
    def __init__(self, base_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_name)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]        # DistilBERT has no pooler
        return F.normalize(cls, dim=-1)          # L2-normalize so dot = cosine

model = Embedder(MODEL_NAME).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
num_training_steps = EPOCHS * math.ceil(len(dl_train))
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.06 * num_training_steps),
    num_training_steps=num_training_steps
)
loss_fn = nn.MSELoss()

# ---- Weight-change tracker helpers ------------------------------------------
def snapshot_params(model):
    # name -> tensor clone
    return {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

@torch.no_grad()
def diff_params(prev, model):
    """
    Returns:
      total_elem_changed: total count of tensor elements whose value changed
      tensor_changed_count: number of parameter tensors with any change
      layer_elem_changed: dict[name] -> how many elements changed in that tensor
      layer_l2_delta: dict[name] -> L2 norm of the parameter delta
    """
    layer_elem_changed = {}
    layer_l2_delta = {}
    total_elem_changed = 0
    tensor_changed_count = 0
    for name, p in model.named_parameters():
        if not p.requires_grad: 
            continue
        delta = p.data - prev[name]
        elem_changed = (delta != 0).sum().item()
        if elem_changed > 0:
            tensor_changed_count += 1
            total_elem_changed += elem_changed
        layer_elem_changed[name] = elem_changed
        layer_l2_delta[name] = delta.pow(2).sum().sqrt().item()
        prev[name] = p.data.clone()  # refresh snapshot
    return total_elem_changed, tensor_changed_count, layer_elem_changed, layer_l2_delta

# ---- Train / Eval ------------------------------------------------------------
def run_epoch(loader, train=True, verbose=True):
    model.train() if train else model.eval()
    total = 0.0

    # weight-change accumulators (training only)
    prev = snapshot_params(model) if train else None
    epoch_elem_changed = 0
    epoch_tensor_changed = 0
    layer_elem_accum = defaultdict(int)
    layer_l2_accum = defaultdict(float)

    for batch in loader:
        for k in list(batch.keys()):
            batch[k] = batch[k].to(device)
        with torch.set_grad_enabled(train):
            e1 = model(batch["input_ids_1"], batch["attention_mask_1"])
            e2 = model(batch["input_ids_2"], batch["attention_mask_2"])
            cos = (e1 * e2).sum(-1)             # dot of normalized = cosine
            loss = loss_fn(cos, batch["score"])
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                # after update, measure param deltas vs previous snapshot
                elem_changed, tens_changed, layer_elem, layer_l2 = diff_params(prev, model)
                epoch_elem_changed  += elem_changed
                epoch_tensor_changed += tens_changed
                for k_name, v in layer_elem.items():
                    layer_elem_accum[k_name] += v
                for k_name, v in layer_l2.items():
                    layer_l2_accum[k_name] += v

        total += loss.item() * batch["score"].size(0)

    avg_loss = total / len(loader.dataset)

    if train and verbose:
        top5 = sorted(layer_l2_accum.items(), key=lambda kv: kv[1], reverse=True)[:5]
        print(f"[weights] elements changed this epoch: {epoch_elem_changed:,}")
        print(f"[weights] tensors with any change:    {epoch_tensor_changed:,}")
        print("[weights] top-5 tensors by L2 movement this epoch:")
        for name, l2 in top5:
            print(f"    {name:55s}  L2Δ={l2:.3f}  elem_changed={layer_elem_accum[name]:,}")

    return avg_loss

def eval_spearman(loader):
    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for batch in loader:
            for k in list(batch.keys()):
                batch[k] = batch[k].to(device)
            e1 = model(batch["input_ids_1"], batch["attention_mask_1"])
            e2 = model(batch["input_ids_2"], batch["attention_mask_2"])
            cos = (e1 * e2).sum(-1).detach().cpu().tolist()
            preds.extend(cos)
            gold.extend(batch["score"].detach().cpu().tolist())
    rho = spearmanr(preds, gold).correlation
    return float(rho)

# ---- Driver ------------------------------------------------------------------
best_dev = -1.0
for epoch in range(1, EPOCHS + 1):
    tr_loss = run_epoch(dl_train, train=True, verbose=True)
    dev_rho = eval_spearman(dl_dev)
    print(f"Epoch {epoch}: train_loss={tr_loss:.4f}  dev_spearman={dev_rho:.4f}")
    if dev_rho > best_dev:
        best_dev = dev_rho
        os.makedirs(OUT_DIR, exist_ok=True)
        model.encoder.save_pretrained(OUT_DIR)
        tok.save_pretrained(OUT_DIR)
        print("✓ Saved best model to", OUT_DIR)

test_rho = eval_spearman(dl_test)
print("Test Spearman:", round(test_rho, 4))
