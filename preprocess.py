import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

SIGMA = 50        # try 10 first, then rerun with 50 to compare

train = pd.read_csv("exoTrain.csv")
test = pd.read_csv("exoTest.csv")
df = pd.concat([train, test], ignore_index=True)

y = (df["LABEL"].values == 2).astype(np.int64)    # 1 = planet
X = df.drop(columns="LABEL").values.astype(np.float32)

X = X - gaussian_filter1d(X, sigma=SIGMA, axis=1)                   # remove slow trends
X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)  # normalize
X = np.clip(X, -5, 5)                                               # clip glitches

np.save(f"X_all_s{SIGMA}.npy", X)
np.save("y_all.npy", y)
print("Saved", X.shape, "planets:", y.sum(), "sigma:", SIGMA)