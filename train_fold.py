import time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score

EPOCHS, N_AUG, FOLDS = 30, 20, 5

F = np.clip(np.load("F_all.npy"), -5, 5)
y = np.load("y_all.npy")
oof = np.zeros(len(y))

def augment(x, rng):
    if rng.random() < 0.5:
        x = x[:, ::-1]
    return (x + rng.normal(0, 0.05, size=x.shape)).astype(np.float32)

def make_model():
    def blk(i, o):
        return [nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
    return nn.Sequential(*blk(2, 16), *blk(16, 32), *blk(32, 64),
                         nn.Flatten(), nn.Linear(64 * 25, 64), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(64, 1))

skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=0)
start = time.time()
fold_ap = []

for fold, (tr, va) in enumerate(skf.split(F, y), 1):
    torch.manual_seed(fold); rng = np.random.default_rng(fold)
    Xtr, ytr, Xva, yva = F[tr], y[tr], F[va], y[va]

    new = np.array([augment(p, rng) for p in Xtr[ytr == 1] for _ in range(N_AUG)])
    Xtr = np.concatenate([Xtr, new])
    ytr = np.concatenate([ytr, np.ones(len(new), dtype=np.int64)])

    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)),
                        batch_size=64, shuffle=True)
    model = make_model()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ytr == 0).sum() / (ytr == 1).sum()))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for ep in range(EPOCHS):
        model.train(); total = 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward(); opt.step(); total += loss.item()
        print(f"\rfold {fold}/{FOLDS} epoch {ep+1}/{EPOCHS} loss {total/len(loader):.3f} "
              f"elapsed {(time.time()-start)/60:.1f} min  ", end="", flush=True)

    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(Xva)).squeeze(1)).numpy()
    oof[va] = p
    fold_ap.append(average_precision_score(yva, p))
    print(f"\rfold {fold}/{FOLDS} done  AUC {roc_auc_score(yva, p):.3f}  AP {fold_ap[-1]:.3f}            ")

print("\n===== Results on ALL stars =====")
print("ROC-AUC          :", round(roc_auc_score(y, oof), 3))
print("Average precision:", round(average_precision_score(y, oof), 3))
print("AP per fold      :", [round(a, 2) for a in fold_ap])
print("\nthreshold  flagged  found    recall  precision")
for t in [0.5, 0.7, 0.9, 0.95, 0.99]:
    pred = (oof > t).astype(int)
    print(f"{t:<10} {pred.sum():<8} {int(pred[y==1].sum())}/{y.sum()}   "
          f"{recall_score(y, pred, zero_division=0):.2f}    {precision_score(y, pred, zero_division=0):.2f}")

np.save("oof_fold.npy", oof)