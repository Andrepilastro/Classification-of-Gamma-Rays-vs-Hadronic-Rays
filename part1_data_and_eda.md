# Part 1 — Data and exploratory analysis

This part loads the MAGIC Gamma Telescope data, checks its quality and describes the 10 features, comparing gammas and hadrons. It also contains the imports for the whole notebook.

**How to read this file.** Each block below is one cell of the notebook, in order: `python` blocks are code cells, `markdown` blocks are text cells. The complete notebook with all four parts is `main.ipynb`.

### Cell 1 · Text cell

```markdown
# Classification of gamma rays vs hadronic showers (MAGIC telescope)
```

### Cell 2 · Code cell

```python
# Only needed on Google Colab (the other libraries are already installed there)
!pip install -q ucimlrepo
```

### Cell 3 · Code cell

```python
# Basic tools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations

# Data
from ucimlrepo import fetch_ucirepo

# Preprocessing, validation and models (scikit-learn)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# Neural network (Keras)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Statistical tests
from scipy.stats import norm, rankdata
from statsmodels.stats.multitest import multipletests

# Reproducibility: the same seed everywhere
SEED = 2004
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
```

### Cell 4 · Text cell

```markdown
## 1. The data

The MAGIC Gamma Telescope dataset (UCI, id 159) contains 19,020 simulated events. Each event is the image left by a particle shower on the camera of the telescope, summarized by 10 features of an ellipse (length, width, size, concentration, asymmetry, angle, distance). The target is the particle that produced the shower: a **gamma** (the signal we want) or a **hadron** (the background).
```

### Cell 5 · Code cell

```python
magic = fetch_ucirepo(id=159)

X = magic.data.features          # the 10 features
y = magic.data.targets.copy()    # the class, "g" or "h" (.copy() avoids a pandas warning)

# Gamma (signal) = 1, hadron (background) = 0
y["class"] = y["class"].map({"g": 1, "h": 0})
assert y["class"].notna().all()

# Name, meaning and unit of each feature
display(magic.variables[["name", "description", "units"]])

# Data quality
print("Missing values:", X.isnull().sum().sum())
print("Duplicated rows:", X.duplicated().sum())
```

### Cell 6 · Text cell

```markdown
There are no missing values. 115 events appear twice (same features and same class): we keep them, since the data are simulated and they are only 0.6% of the events.
```

### Cell 7 · Code cell

```python
counts = y["class"].value_counts().sort_index()   # index 0 = hadron, 1 = gamma

plt.figure(figsize=(6, 4))
bars = plt.bar(["hadron", "gamma"], counts.values)
plt.bar_label(bars, labels=[f"{n} ({n / len(y):.0%})" for n in counts.values])
plt.title("Number of events per class")
plt.show()
```

### Cell 8 · Text cell

```markdown
The classes are unbalanced: 65% gammas and 35% hadrons. In real observations hadrons are the large majority, so these proportions only come from the simulation. Moreover, accepting a hadron as a gamma is worse than losing a gamma. For both reasons we evaluate the models with the ROC curve and not with the accuracy.
```

### Cell 9 · Code cell

```python
# Summary statistics, one row per feature
X.describe().T.round(2)
```

### Cell 10 · Text cell

```markdown
The features have very different scales (`fConc` is between 0 and 1, `fDist` goes up to about 500), so the models based on distances or gradients (logistic regression, SVM, neural network) will use standardized features. `fAsym`, `fM3Long` and `fM3Trans` can be negative: they measure an asymmetry, with a sign.
```

### Cell 11 · Code cell

```python
# Copy of the features with a readable class label, used for all the plots by class
df = X.copy()
df["class"] = pd.Categorical(y["class"].map({1: "gamma", 0: "hadron"}), categories=["gamma", "hadron"])

fig, axes = plt.subplots(5, 2, figsize=(14, 16))
for ax, feature in zip(axes.ravel(), X.columns):
    # each class is normalized separately, so that the two shapes can be compared
    sns.histplot(data=df, x=feature, hue="class", stat="density", common_norm=False,
                 bins=40, element="step", ax=ax)
plt.suptitle("Distribution of each feature by class")
plt.tight_layout()
plt.show()
```

### Cell 12 · Text cell

```markdown
- `fAlpha` shows the clearest difference: gammas are concentrated near 0° (median 9.7°), while hadrons are spread almost uniformly between 0° and 90° (median 43.4°). Gamma showers point towards the centre of the camera, hadron showers come from all directions.
- `fLength`, `fWidth`, `fAsym` and `fM3Long` have long tails. These extreme values are real (large or irregular showers), not errors, so we do not remove them.
- For several features the two classes have a similar centre, but hadrons are much more spread out (e.g. `fWidth`, `fM3Trans`): hadron showers are more irregular.
```

### Cell 13 · Code cell

```python
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for ax, feature in zip(axes.ravel(), X.columns):
    sns.boxplot(data=df, x="class", y=feature, ax=ax)
    ax.set_xlabel("")
plt.suptitle("Box plots by class")
plt.tight_layout()
plt.show()
```

### Cell 14 · Text cell

```markdown
The box plots confirm it: `fWidth` has the same median in both classes (17.1 vs 17.4), but its interquartile range is more than twice as large for hadrons (25.2 vs 10.4). The many points beyond the whiskers are the long tails seen above, not outliers to remove.
```

### Cell 15 · Code cell

```python
# How well does each feature separate the classes on its own?
# AUC = 0.5: no information, AUC = 1: perfect separation.
# We take max(AUC, 1 - AUC) because a feature can be larger for hadrons instead of gammas.
single_auc = pd.Series({feature: roc_auc_score(y["class"], X[feature]) for feature in X.columns})
single_auc = np.maximum(single_auc, 1 - single_auc).sort_values()

single_auc.plot(kind="barh", figsize=(7, 4))
plt.axvline(0.5, color="grey", linestyle="--")
plt.xlim(0.4, 1)
plt.title("ROC-AUC of each feature used alone")
plt.show()
```

### Cell 16 · Text cell

```markdown
`fAlpha` alone reaches an AUC of 0.785, far ahead of the other features, while `fConc`, `fConc1` and `fM3Trans` alone are almost useless (≈ 0.5). Yet the models below reach about 0.93: most of the information lies in the combination of the features. This is why the non-linear models will perform much better than a linear one.
```

### Cell 17 · Code cell

```python
# Pearson measures linear relations. Spearman (based on ranks) measures any monotone relation
# and is less sensitive to the long tails.
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, method in zip(axes, ["pearson", "spearman"]):
    sns.heatmap(X.corr(method=method), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"{method.capitalize()} correlation")
plt.tight_layout()
plt.show()
```

### Cell 18 · Text cell

```markdown
- `fLength`, `fWidth`, `fSize`, `fConc` and `fConc1` form a block of strongly correlated features: they all describe how big and how concentrated the shower is. `fConc` and `fConc1` are almost the same variable (0.98).
- Spearman correlations are often stronger than Pearson ones (`fWidth`–`fSize`: 0.84 against 0.72): the relations are monotone but not linear.
- `fAlpha`, `fAsym` and `fM3Trans` are almost uncorrelated with the other features.
- This redundancy does not hurt the predictions, but it makes the coefficients of the logistic regression and the importances of the trees harder to interpret.
```

### Cell 19 · Code cell

```python
# Scatter plots of the four most useful features, on 2000 random events to keep them readable
sns.pairplot(df.sample(2000, random_state=SEED), vars=["fAlpha", "fLength", "fWidth", "fSize"],
             hue="class", corner=True, diag_kws={"common_norm": False}, plot_kws={"s": 8, "alpha": 0.4})
plt.show()
```

### Cell 20 · Text cell

```markdown
Gammas form a compact group with small `fAlpha`, `fLength` and `fWidth`, while hadrons are much more scattered.
```
