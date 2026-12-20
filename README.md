<div align="center">

# 🪐 Transit Hunter

### Finding exoplanets in NASA Kepler data with BLS, phase folding and a 1D CNN

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-Transit_Simulator-ff9800?style=for-the-badge)](https://koder02.github.io/transit-hunter/transit_simulator.html)

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![NASA Kepler](https://img.shields.io/badge/Data-NASA_Kepler-0B3D91?logo=nasa&logoColor=white)
![Status](https://img.shields.io/badge/Status-Learning_Project-success)

<br>

![Simulator](docs/simulator.png)

*An interactive simulator: watch a planet cross its star and see the light curve dip in real time.*

</div>

---

## 🌌 The idea

When a planet passes in front of its star, the star gets slightly dimmer. This is called a **transit**.

```
ΔF / F  ≈  (Rp / R★)²
```

Jupiter blocks about **1%** of the Sun's light. Earth blocks only **0.008%**. NASA's Kepler telescope watched about **150,000 stars**, so checking them by hand is impossible. This project teaches a model to spot those dips automatically.

## ▶️ Try it

| | |
|---|---|
| 🎮 **Transit simulator** | [Open the live demo](https://koder02.github.io/transit-hunter/transit_simulator.html) |
| 🎬 **Full video demo** | [Watch on YouTube](https://youtu.be/YOUR-VIDEO-ID) |

The simulator lets you change the planet size, orbit tilt and noise, and fold the light curve to see how stacking many transits reveals a tiny dip.

## 🔭 Pipeline

```mermaid
flowchart LR
    A[🛰️ NASA Kepler<br>light curves] --> B[🧹 Clean<br>detrend + normalize]
    B --> C[🔍 BLS<br>find period]
    C --> D[🔄 Phase fold<br>global + local view]
    D --> E[🧠 1D CNN]
    E --> F[⭐ Ranked<br>planet candidates]
```

## 🧪 What I built

- ✅ Found **Kepler-10b** (period 0.8375 days) in raw NASA data using Box Least Squares
- ✅ Explored the Kaggle Kepler dataset: **5,657 stars, only 42 planets (0.7%)**
- ✅ Trained a class-weighted **1D CNN** to handle the extreme imbalance
- ✅ Added **data augmentation** (time shifts, flips, noise)
- ✅ Validated honestly with **5-fold cross-validation** on all 42 planets
- ✅ Added **phase folding** (global and local views) and trained a second CNN
- ✅ Combined both models by averaging their ranks
- ✅ Built an **interactive transit simulator** in plain HTML, CSS and JavaScript

## 📊 Results

5-fold cross-validation, where every star is scored by a model that never saw it.

| Model | ROC-AUC | Average Precision |
|---|:---:|:---:|
| Raw CNN | **0.921** | 0.162 |
| Folded CNN | 0.789 | 0.303 |
| **Combined** | 0.895 | **0.338** |

> 🎯 **Review only the top 50 ranked stars (under 1% of the data) and you find 18 of the 42 planets.** The top 200 finds 28.

Random guessing would give an average precision of about 0.007, so the combined model is roughly **50× better than chance**.

## 💡 Lessons learned

1. **A tiny test set lies.** My first test had only 5 planets and showed 100% recall. Cross-validation on all 42 showed the real performance was far lower.
2. **Accuracy is useless here.** A model that always says "no planet" is 99.3% accurate and finds nothing. I used recall, precision and average precision instead.
3. **Domain knowledge beats a bigger model.** Phase folding, an idea from astronomy, nearly doubled precision (0.162 to 0.303).
4. **Preprocessing was not the bottleneck.** Changing the detrending filter size made no difference. The model could not see periodicity until I gave it folded data.

## ⚠️ Limitations

- Only 42 labeled planets, so results swing between folds (average precision from 0.06 to 0.44).
- BLS sometimes locks onto the wrong period, so the planet is lost before the CNN sees it.
- The Kaggle data has no timestamps, so I assumed even 30-minute spacing.
- This is a learning project, not a research-grade planet finder.

## 🗂️ Project structure

```
transit-hunter/
├── transit_simulator.html   # interactive simulator (open in any browser)
├── demo.py                  # find Kepler-10b with lightkurve + BLS
├── explore.py               # look at the dataset and class imbalance
├── preprocess.py            # detrend, normalize, clip
├── train_cnn.py             # raw-curve CNN with cross-validation
├── fold_features.py         # BLS + phase folding for every star
├── train_fold.py            # CNN on folded views
├── check.py                 # combine both models, top-N results
└── docs/                    # screenshots and GIFs
```

## 🚀 Run it yourself

```bash
git clone https://github.com/Koder02/transit-hunter.git
cd transit-hunter
python -m venv exo-env
exo-env\Scripts\activate          # Mac/Linux: source exo-env/bin/activate
pip install lightkurve numpy pandas scikit-learn scipy astropy torch matplotlib
```

1. Download `exoTrain.csv` and `exoTest.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data) into the project folder.
2. Run the pipeline in order:

```bash
python preprocess.py       # clean the data
python train_cnn.py        # raw CNN (about 7 min)
python fold_features.py    # BLS + folding (about 10 min)
python train_fold.py       # folded CNN (about 10 min)
python check.py            # combined results
```

To try only the simulator, open `transit_simulator.html` in your browser. No install needed.

## 🔮 What's next

- [ ] Try the top 3 BLS periods per star, so fewer planets are lost to a wrong period
- [ ] Two-branch CNN (separate global and local views)
- [ ] Train on more confirmed planets using lightkurve
- [ ] Streamlit app to upload a light curve and get a verdict

## 🙏 Credits

- Data: [NASA Kepler mission](https://www.nasa.gov/mission_pages/kepler/main/index.html) and the [Kaggle Kepler Labelled Time Series dataset](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)
- Libraries: lightkurve, astropy, PyTorch, scikit-learn
- Inspired by a post from [@chrispathway](https://www.instagram.com/chrispathway/)

---

<div align="center">

⭐ If you found this interesting, consider starring the repo.

</div>
