import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score

SIGMA = 50        # must match the value used in preprocess.py
EPOCHS = 20
N_AUG = 20
FOLDS = 5

X = np.load(f"X_all_s{SIGMA}.npy")
y = np.load("y_all.npy")
oof = np.zeros(len(y))          # out-of-fold predictions (each star scored once, unseen)

def augment(x, rng):
    x = np.roll(x, rng.integers(0, len(x)))
    if rng.random() < 0.5:
        x = x[::-1]
    return (x + rng.normal(0, 0.1, size=x.shape)).astype(np.float32)

def make_model():
    return nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=5), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(16, 32, kernel_size=5), nn.ReLU(), nn.MaxPool1d(4),
        nn.Conv1d(32, 64, kernel_size=5), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(64, 1),
    )

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=0)
start = time.time()
fold_ap = []

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    torch.manual_seed(fold)
    rng = np.random.default_rng(fold)

    Xtr, ytr = X[tr_idx], y[tr_idx]
    Xva, yva = X[va_idx], y[va_idx]

    # augment ONLY the training planets of this fold
    planets = Xtr[ytr == 1]
    new = np.array([augment(p, rng) for p in planets for _ in range(N_AUG)])
    Xtr = np.concatenate([Xtr, new])
    ytr = np.concatenate([ytr, np.ones(len(new), dtype=np.int64)])

    loader = DataLoader(
        TensorDataset(torch.tensor(Xtr).unsqueeze(1), torch.tensor(ytr, dtype=torch.float32)),
        batch_size=64, shuffle=True)

    model = make_model()
    pos_weight = torch.tensor((ytr == 0).sum() / (ytr == 1).sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            opt.step()
            total += loss.item()
        elapsed = (time.time() - start) / 60
        print(f"\rfold {fold}/{FOLDS}  epoch {epoch+1}/{EPOCHS}  "
              f"loss {total/len(loader):.3f}  elapsed {elapsed:.1f} min   ", end="", flush=True)

    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xva).unsqueeze(1)).squeeze(1)).numpy()
    oof[va_idx] = p
    ap = average_precision_score(yva, p)
    fold_ap.append(ap)
    print(f"\rfold {fold}/{FOLDS} done  planets in fold: {yva.sum()}  "
          f"AUC {roc_auc_score(yva, p):.3f}  AP {ap:.3f}                    ")

print("\n===== Results on ALL stars (each scored by a model that never saw it) =====")
print("ROC-AUC          :", round(roc_auc_score(y, oof), 3))
print("Average precision:", round(average_precision_score(y, oof), 3))
print("AP per fold      :", [round(a, 2) for a in fold_ap])
print(f"\nthreshold  flagged  found       recall  precision")
for t in [0.5, 0.7, 0.9, 0.95, 0.99]:
    pred = (oof > t).astype(int)
    print(f"{t:<10} {pred.sum():<8} {int(pred[y==1].sum())}/{y.sum()}      "
          f"{recall_score(y, pred, zero_division=0):.2f}    "
          f"{precision_score(y, pred, zero_division=0):.2f}")

np.save(f"oof_s{SIGMA}.npy", oof)