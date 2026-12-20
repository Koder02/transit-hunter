import numpy as np
from sklearn.metrics import (precision_score, recall_score,
                             roc_auc_score, average_precision_score)

y_test = np.load("y_test.npy")
probs = np.load("probs_test.npy")

print("ROC-AUC          :", round(roc_auc_score(y_test, probs), 3))
print("Average precision:", round(average_precision_score(y_test, probs), 3))
print()
print("threshold  flagged  found  recall  precision")
for t in [0.5, 0.7, 0.9, 0.95, 0.99, 0.999]:
    pred = (probs > t).astype(int)
    print(f"{t:<10} {pred.sum():<8} {int(pred[y_test==1].sum())}/5    "
          f"{recall_score(y_test, pred, zero_division=0):.2f}    "
          f"{precision_score(y_test, pred, zero_division=0):.2f}")