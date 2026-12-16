import copy
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.features  # lets joblib find build_features inside the saved pipeline

np.random.seed(42)
torch.manual_seed(42)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()

# same fitted preprocessing as the Stage 2 model (dense arrays)
xgb_pipe = joblib.load("models/cancel_pipeline.joblib")
front = Pipeline(xgb_pipe.steps[:-1])
X_all = front.transform(train).astype(np.float32)
X_test = front.transform(test).astype(np.float32)

# 20% of the training set is held out as the quiz (stratified, seed 42)
idx_fit, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42, stratify=y_train)
X_fit, y_fit = X_all[idx_fit], y_train[idx_fit]
X_val, y_val = X_all[idx_val], y_train[idx_val]
n_in = X_fit.shape[1]


class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                     # no batch norm, no ReLU after the output
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))           # batch norm BEFORE the activation
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                   # raw score (logit)


model = MLP(n_in)

# parameter count, two ways
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_code = sum(p.numel() for p in model.parameters())
assert by_formula == by_code
print("parameters: formula", by_formula, "= code", by_code)

pos_weight = torch.tensor((y_fit == 0).sum() / (y_fit == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)     # sigmoid + BCE, rare class weighted up
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit.astype(np.float32))),
                    batch_size=256, shuffle=True)


def logits_of(m, X):
    m.eval()
    with torch.no_grad():                                 # no gradient tracking when evaluating
        return m(torch.from_numpy(X)).numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


rows, best_ap, best_state, bad, stopped = [], -1.0, None, 0, "reached the 60-epoch cap"
for epoch in range(1, 61):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                             # 1. clear old gradients
        logits = model(xb)                                # 2. forward pass
        loss = loss_fn(logits, yb)                        # 3. loss
        loss.backward()                                   # 4. backward pass
        optimizer.step()                                  # 5. update the weights
        total += loss.item() * len(xb)
    val_ap = average_precision_score(y_val, sigmoid(logits_of(model, X_val)))
    lr_used = optimizer.param_groups[0]["lr"]
    rows.append((epoch, total / len(X_fit), val_ap, lr_used))
    scheduler.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_state, bad = val_ap, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= 8:
            stopped = f"early stopping at epoch {epoch} (no improvement for 8 epochs)"
            break

model.load_state_dict(best_state)
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = MLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
assert np.abs(logits_of(model, X_val) - logits_of(fresh, X_val)).max() < 1e-6
print("checkpoint reload assertion passed")

COST_FN, COST_FP = 120, 15


def cost_stats(y, prob, t):
    tn, fp, fn, tp = confusion_matrix(y, (prob >= t).astype(int), labels=[0, 1]).ravel()
    return 1000 * (COST_FN * fn + COST_FP * fp) / len(y), tp, fp, fn


# cut-off for the network: chosen by cost on the quiz (validation) predictions only
val_prob = sigmoid(logits_of(model, X_val))
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
nn_t = min(grid, key=lambda t: cost_stats(y_val, val_prob, t)[0])
nn_test_prob = sigmoid(logits_of(model, X_test))

xgb_t = json.load(open("models/cancel_threshold.json"))["threshold"]
xgb_test_prob = xgb_pipe.predict_proba(test)[:, 1]

table = []
for name, prob, t in [("XGBoost (Stage 2)", xgb_test_prob, xgb_t), ("Neural network", nn_test_prob, nn_t)]:
    cost, tp, fp, fn = cost_stats(y_test, prob, t)
    table.append(f"| {name} | {t:.2f} | {average_precision_score(y_test, prob):.4f} | "
                 f"{tp / (tp + fn):.4f} | {tp / (tp + fp) if tp + fp else 0:.4f} | {cost:.1f} |")

lines = ["# Stage 3: neural-network challenger", "",
         f"Architecture: {n_in} inputs, 64 (batch norm, ReLU), 32 (batch norm, ReLU), 1 output. He initialisation.", "",
         f"Parameters by formula: {by_formula}. By sum(p.numel()): {by_code}. They are equal.",
         "Loss: BCE with logits, positive class weighted by the negative-to-positive ratio. Optimiser: Adam.",
         "Batches of 256; validation set = 20% of training (stratified, seed 42).", "",
         f"Training stopped: {stopped}. Best validation PR-AUC: {best_ap:.4f}.",
         "Checkpoint reload assertion (logits match within 1e-6): passed.", "",
         "| epoch | training loss | validation PR-AUC | learning rate |", "|---|---|---|---|"]
lines += [f"| {e} | {l:.4f} | {a:.4f} | {lr:.6f} |" for e, l, a, lr in rows]
lines += ["", "## Test set comparison", "",
          "Network cut-off chosen by cost on the validation set; XGBoost cut-off from Stage 2 (training out-of-fold).", "",
          "| model | cut-off | PR-AUC | recall | precision | cost (INR per 1,000 orders) |",
          "|---|---|---|---|---|---|"] + table

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partB_neural_notes.md"):
    with open("docs/partB_neural_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))