import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score
from scipy.stats import rankdata

y = np.load("y_all.npy")
a = np.load("oof_s10.npy")        # raw CNN
b = np.load("oof_fold.npy")       # folded CNN

# combine by averaging ranks (both models contribute equally)
c = (rankdata(a) + rankdata(b)) / (2 * len(y))

for name, s in [("raw", a), ("folded", b), ("combined", c)]:
    print(f"{name:9} AUC {roc_auc_score(y, s):.3f}  AP {average_precision_score(y, s):.3f}")

print("\ncombined: top-N stars reviewed -> planets found")
order = np.argsort(-c)
for n in [50, 100, 200, 400]:
    print(f"top {n:<4} {int(y[order[:n]].sum())}/42 found")