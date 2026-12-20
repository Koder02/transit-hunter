# Transit Hunter

Finding exoplanets in Kepler light curves with BLS, phase folding and a 1D CNN, plus an interactive transit simulator.

**[Try the simulator](https://koder02.github.io/transit-hunter/transit_simulator.html)**

![Simulator](docs/simulator.png)

## The idea

When a planet passes in front of its star, the star dims slightly. The dip depth follows ΔF/F ≈ (Rp/R★)². Kepler measured about 150,000 stars, so a model has to find these dips automatically.

## Pipeline

NASA Kepler data → clean (remove slow trends, normalize) → BLS period search → phase fold → 1D CNN → ranked candidates

## What I did

1. Found Kepler-10b (period 0.8375 days) in raw NASA data using lightkurve and Box Least Squares.
2. Loaded the Kaggle Kepler labelled dataset (5,657 stars, 42 planets, about 0.7% positive).
3. Trained a class-weighted 1D CNN on raw curves.
4. Added data augmentation and 5-fold cross-validation.
5. Added phase folding (global and local views) and trained a second CNN on it.
6. Combined both models by averaging their ranks.

## Results (5-fold cross-validation, all 42 planets)

| Model | ROC-AUC | Average precision |
|---|---|---|
| Raw CNN | 0.921 | 0.162 |
| Folded CNN | 0.789 | 0.303 |
| Combined | 0.895 | 0.338 |

Reviewing the top 50 ranked stars (under 1% of the data) finds 18 of the 42 planets. The top 200 finds 28.

## Lessons learned

- My first test used only 5 planets and showed 100% recall. Cross-validation on all 42 showed the real performance was much lower.
- Accuracy is meaningless with 0.7% positives, so I used average precision and recall.
- Phase folding gave the biggest precision gain.

## Limitations

This is a learning project. With only 42 planets, results vary a lot between folds. BLS sometimes locks onto the wrong period, which loses planets before the CNN sees them.

## Run it

```bash
pip install lightkurve numpy pandas scikit-learn scipy astropy torch matplotlib
python preprocess.py
python fold_features.py
python train_cnn.py
python train_fold.py
python check.py
```

Dataset: [Kepler Labelled Time Series Data on Kaggle](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data). Download `exoTrain.csv` and `exoTest.csv` into the project folder.

Inspired by a post from @chrispathway.
