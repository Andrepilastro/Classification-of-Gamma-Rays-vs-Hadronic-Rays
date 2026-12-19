# Part 3 — Models

This part trains six classifiers, from the simplest (linear) to the most flexible: logistic regression, logistic regression with second-order terms, SVM, random forest, gradient boosting and a neural network (MLP).

**How to read this file.** Each block below is one cell of the notebook, in order: `python` blocks are code cells, `markdown` blocks are text cells. The complete notebook with all four parts is `main.ipynb`.

### Cell 1 · Text cell

```markdown
## 3. Models

We compare six classifiers of increasing flexibility: logistic regression (linear boundary), logistic regression with second-order terms (quadratic boundary), SVM with a Gaussian kernel, random forest, gradient boosting and a small neural network (MLP).

**How we choose the hyperparameters.** Every model except the MLP is tuned in the same way: `GridSearchCV` tries every combination of a grid with the 5 folds defined above and the ROC-AUC as score, then refits the best combination on the whole training set. The scaling (and the polynomial expansion) is inside a `Pipeline`, so it is learned on the training folds only. For C we use values on a logarithmic scale around the default C = 1, because its effect is multiplicative. For the tree ensembles we tune the number of trees and how complex each tree is.
```

### Cell 2 · Code cell

```python
def tune(model, param_grid):
    # Try every combination of param_grid with 5-fold CV, then refit the best one on the whole training set
    search = GridSearchCV(model, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print("Best CV ROC-AUC:", round(search.best_score_, 4))
    return search.best_estimator_
```

### Cell 3 · Text cell

```markdown
### 3.1 Logistic regression

A linear model of the log-odds, with an L2 penalty (the smaller C, the stronger the penalty).
```

### Cell 4 · Code cell

```python
best_logistic = tune(
    Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]),
    {"model__C": [0.01, 0.1, 1, 10, 100]},
)
```

### Cell 5 · Code cell

```python
# Coefficients on standardized features, so they can be compared with each other
coefficients = pd.Series(best_logistic.named_steps["model"].coef_[0], index=X.columns).sort_values()

coefficients.plot(kind="barh", figsize=(7, 4))
plt.title("Logistic regression coefficients")
plt.show()
```

### Cell 6 · Text cell

```markdown
Best C = 0.1 (CV ROC-AUC ≈ 0.843). `fLength` (−1.26) and `fAlpha` (−1.18) have the largest effects: long ellipses and large angles make a gamma less likely. The coefficients of correlated features are not reliable (`fConc` and `fConc1` have correlation 0.98 but very different coefficients). Above all, the model is linear: it cannot use the differences in spread between the classes seen in part 1, which explains its much lower AUC.
```

### Cell 7 · Text cell

```markdown
### 3.2 Logistic regression with second-order terms

To go beyond a linear boundary, we add the squares and the pairwise products of the 10 features (65 features in total). It is still a logistic regression, but the boundary can now be curved.
```

### Cell 8 · Code cell

```python
best_poly_logistic = tune(
    Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),   # adds squares and products
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ]),
    {"model__C": [0.01, 0.1, 1, 10, 100]},
)
```

### Cell 9 · Text cell

```markdown
The CV ROC-AUC jumps from 0.843 to about 0.913 (best C = 100; the score is almost flat for C ≥ 1). The weakness of the logistic regression was its linear boundary, not the model itself.
```

### Cell 10 · Text cell

```markdown
### 3.3 Support vector machine (SVM)

The SVM looks for the boundary with the largest margin; C balances a wide margin against training errors. The Gaussian (RBF) kernel exp(−γ‖x − x′‖²) makes the boundary non-linear, and γ controls how local it is.
```

### Cell 11 · Code cell

```python
best_svm = tune(
    Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf"))]),
    {
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": [0.01, 0.1, 1],   # the default "scale" equals 1/10 = 0.1 on standardized data
    },
)
```

### Cell 12 · Text cell

```markdown
Best C = 100 and γ = 0.1 (CV ROC-AUC ≈ 0.925). C = 100 is the largest value tried, so a larger C might be slightly better. The SVM is the slowest model to train.
```

### Cell 13 · Text cell

```markdown
### 3.4 Random forest

Many deep trees, each one grown on a bootstrap sample of the training set and choosing among √10 ≈ 3 random features at each split. Averaging them strongly reduces the variance of a single tree.
```

### Cell 14 · Code cell

```python
best_rf = tune(
    RandomForestClassifier(random_state=SEED),   # the parallel work is done by GridSearchCV (n_jobs=-1)
    {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 5],
        "max_features": ["sqrt"],
    },
)
```

### Cell 15 · Code cell

```python
importance = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values()

importance.plot(kind="barh", figsize=(7, 4))
plt.title("Random forest feature importance")
plt.xlabel("Mean decrease in impurity")
plt.show()
```

### Cell 16 · Text cell

```markdown
Best: 400 trees, no depth limit, leaves of 1 event (CV ROC-AUC ≈ 0.936). `fAlpha` is by far the most important feature, followed by `fLength`, `fWidth` and `fSize`. These importances are biased when features are correlated (`fConc` and `fConc1` share their importance).
```

### Cell 17 · Text cell

```markdown
### 3.5 Gradient boosting

Boosting also combines many trees, but builds them one after the other: each new tree corrects the errors of the current ensemble (it is fitted to the pseudo-residuals of the logistic loss), and its contribution is shrunk by the learning rate. Bagging and random forests mainly reduce variance; boosting mainly reduces bias, so it uses small trees. This cell takes a few minutes.
```

### Cell 18 · Code cell

```python
best_gb = tune(
    GradientBoostingClassifier(random_state=SEED),
    {
        "n_estimators": [100, 300, 500],   # number of trees (boosting rounds)
        "learning_rate": [0.05, 0.1],      # how much each new tree contributes
        "max_depth": [3, 5],               # size of each tree
    },
)
```

### Cell 19 · Text cell

```markdown
Best: 300 trees, learning rate 0.1, depth 5 (CV ROC-AUC ≈ 0.935). Larger values (depth 7 or learning rate 0.2) did not improve the CV score. Boosting performs like the random forest.
```

### Cell 20 · Text cell

```markdown
### 3.6 Neural network (MLP)

A small neural network: 10 inputs → 32 neurons (ReLU) → 16 neurons (ReLU) → 2 outputs (softmax), 914 parameters. It is trained with Adam (learning rate 0.001) on mini-batches of 128 events, minimizing the cross-entropy. Unlike the other models it is not tuned by cross-validation: 20% of the training set is kept aside as a validation set, to stop the training when the validation loss stops improving (early stopping).
```

### Cell 21 · Code cell

```python
# Validation set for early stopping (20% of the training set)
X_mlp_train, X_mlp_val, y_mlp_train, y_mlp_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED
)

# The scaler is learned on the MLP training part only
scaler_mlp = StandardScaler()
X_mlp_train_scaled = scaler_mlp.fit_transform(X_mlp_train)
X_mlp_val_scaled = scaler_mlp.transform(X_mlp_val)
X_mlp_test_scaled = scaler_mlp.transform(X_test)
```

### Cell 22 · Code cell

```python
mlp = keras.Sequential([
    layers.Input(shape=(10,)),
    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(2, activation="softmax"),   # probabilities of hadron (0) and gamma (1)
])

mlp.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",   # cross-entropy with labels 0/1
    metrics=["accuracy"],                     # only to follow the training: the loss is what is minimized
)
mlp.summary()
```

### Cell 23 · Code cell

```python
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,                 # stop after 10 epochs without improvement of the validation loss
    restore_best_weights=True,   # and go back to the best epoch
)

history = mlp.fit(
    X_mlp_train_scaled, y_mlp_train,
    validation_data=(X_mlp_val_scaled, y_mlp_val),
    epochs=100,
    batch_size=128,
    callbacks=[early_stopping],
    verbose=0,
)

print("Epochs run:", len(history.history["loss"]))
print("Best epoch:", np.argmin(history.history["val_loss"]) + 1)
```

### Cell 24 · Code cell

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, metric in zip(axes, ["loss", "accuracy"]):
    ax.plot(history.history[metric], label="training")
    ax.plot(history.history["val_" + metric], label="validation")
    ax.set_xlabel("Epoch")
    ax.set_title(f"MLP {metric}")
    ax.legend()
    ax.grid()
plt.show()
```

### Cell 25 · Text cell

```markdown
In our run the training stopped after 78 epochs (best epoch 68). The training and validation curves stay close, so there is no sign of overfitting, and we did not add dropout or batch normalization. Limitation: the architecture was not tuned and the network sees only 80% of the training set, so the comparison is slightly unfavourable to the MLP.
```
