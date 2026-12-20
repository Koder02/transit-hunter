import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Load the data
train = pd.read_csv("exoTrain.csv")
test = pd.read_csv("exoTest.csv")

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# 2. Look at the labels
print("\nTrain label counts (1 = no planet, 2 = planet):")
print(train["LABEL"].value_counts())

print("\nTest label counts:")
print(test["LABEL"].value_counts())

# 3. Percentage of planet stars
planet_pct = (train["LABEL"] == 2).mean() * 100
print(f"\nPlanet stars in train: {planet_pct:.2f}%")

# 4. Plot one planet star and one non-planet star
planet_row = train[train["LABEL"] == 2].iloc[0, 1:].values
normal_row = train[train["LABEL"] == 1].iloc[0, 1:].values

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
axes[0].plot(planet_row, linewidth=0.6)
axes[0].set_title("Star WITH a planet (label 2)")
axes[1].plot(normal_row, linewidth=0.6)
axes[1].set_title("Star WITHOUT a planet (label 1)")
plt.tight_layout()
plt.savefig("5_planet_vs_normal.png")
plt.close()
print("\nSaved 5_planet_vs_normal.png")