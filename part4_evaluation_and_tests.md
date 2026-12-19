# Part 4 — Evaluation on the test set and statistical tests

This part uses the test set for the first time: ROC curves and AUC, performance at low false positive rates, confusion matrices, and DeLong tests with Holm's correction to check which differences are significant.

**How to read this file.** Each block below is one cell of the notebook, in order: `python` blocks are code cells, `markdown` blocks are text cells. The complete notebook with all four parts is `main.ipynb`.

### Cell 1 · Text cell

```markdown
## 4. Evaluation on the test set

The test set is used here for the first time. For each model we compute a score for every test event: the probability of being a gamma (for the SVM, the signed distance to the boundary). The ROC curve and the AUC only depend on how the events are ranked by this score.
```

### Cell 2 · Code cell

```python
all_predictions = {
    "Logistic Regression": best_logistic.predict_proba(X_test)[:, 1],
    "Polynomial Logistic Regression": best_poly_logistic.predict_proba(X_test)[:, 1],
    "SVM": best_svm.decision_function(X_test),   # a score, not a probability
    "Random Forest": best_rf.predict_proba(X_test)[:, 1],
    "Gradient Boosting": best_gb.predict_proba(X_test)[:, 1],
    "MLP": mlp.predict(X_mlp_test_scaled, verbose=0)[:, 1],
}
```

### Cell 3 · Code cell

```python
roc_results = {}   # model -> (false positive rates, true positive rates, thresholds)
auc_results = {}   # model -> test AUC

plt.figure(figsize=(8, 6))
for name, scores in all_predictions.items():
    roc_results[name] = roc_curve(y_test, scores)
    auc_results[name] = roc_auc_score(y_test, scores)
    fpr, tpr, _ = roc_results[name]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_results[name]:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
plt.xlabel("False positive rate (hadrons accepted)")
plt.ylabel("True positive rate (gammas kept)")
plt.title("ROC curves on the test set")
plt.legend(loc="lower right")
plt.grid()
plt.show()

display(pd.Series(auc_results, name="Test AUC").sort_values(ascending=False).round(4))
```

### Cell 4 · Text cell

```markdown
On the test set the ranking is: random forest (0.933), gradient boosting (0.929), SVM (0.923), MLP (≈ 0.92), logistic regression with second-order terms (0.907), logistic regression (0.827). The test AUCs are very close to the cross-validation ones, so the choice of the hyperparameters did not overfit.
```

### Cell 5 · Text cell

```markdown
### Performance at low false positive rates

Accepting a hadron as a gamma is worse than losing a gamma, so the dataset description recommends looking at the part of the ROC curve where the false positive rate (FPR) is small: 1%, 2%, 5%, 10% and 20%.
```

### Cell 6 · Code cell

```python
plt.figure(figsize=(5, 3.6))
for name, (fpr, tpr, _) in roc_results.items():
    plt.plot(fpr, tpr, label=f"{name} ({auc_results[name]:.3f})")
plt.xlim(0, 0.2)
plt.ylim(0, 1)
plt.xlabel("False positive rate (hadrons accepted)")
plt.ylabel("True positive rate (gammas kept)")
plt.legend(loc="lower right", fontsize=7, title="Model (test AUC)", title_fontsize=7)
plt.grid(alpha=0.3)
plt.savefig("fig_roc_low_fpr.pdf", bbox_inches="tight")   # figure used in the report
plt.show()
```

### Cell 7 · Code cell

```python
# Share of gammas kept (TPR) when at most 1%, 2%, 5%, 10% or 20% of the hadrons are accepted (FPR)
fpr_levels = [0.01, 0.02, 0.05, 0.1, 0.2]

tpr_table = pd.DataFrame(
    {name: [tpr[fpr <= level].max() for level in fpr_levels] for name, (fpr, tpr, _) in roc_results.items()},
    index=[f"FPR ≤ {level:.0%}" for level in fpr_levels],
).T
display(tpr_table.round(3))
```

### Cell 8 · Text cell

```markdown
The random forest is the best model at almost every FPR level, and its advantage is largest where it matters most: with 1% of hadrons accepted it keeps about 35% of the gammas, against about 27% for gradient boosting and 24% for the SVM. The linear logistic regression is almost useless in this region (4% of the gammas at FPR 1%).
```

### Cell 9 · Code cell

```python
# Confusion matrices of the best model, with two different thresholds
best_name = max(auc_results, key=auc_results.get)
scores = all_predictions[best_name]
fpr, tpr, thresholds = roc_results[best_name]

thresholds_to_compare = {
    "default threshold": 0 if best_name == "SVM" else 0.5,   # the SVM gives scores, not probabilities
    "FPR ≤ 5%": thresholds[fpr <= 0.05][-1],                  # lowest threshold that keeps FPR ≤ 5%
}

for title, threshold in thresholds_to_compare.items():
    predicted = (scores >= threshold).astype(int)
    print(f"{best_name}, {title}:")
    display(pd.DataFrame(confusion_matrix(y_test, predicted),
                         index=["true hadron", "true gamma"], columns=["predicted hadron", "predicted gamma"]))
```

### Cell 10 · Text cell

```markdown
With the default threshold (0.5) the random forest keeps 94% of the gammas but also accepts 25% of the hadrons (493 out of 2006). Moving the threshold so that only 5% of the hadrons are accepted (100 out of 2006) still keeps 62% of the gammas. The threshold must be chosen according to the purity required by the experiment, not fixed at 0.5.
```

### Cell 11 · Text cell

```markdown
## 5. Are the differences significant?

The AUCs are estimated on a finite test set, so they are random. To compare two models we use **DeLong's test**, which takes into account that all the models are evaluated on the same events (their AUCs are correlated). It also gives a 95% confidence interval for each AUC.

With 6 models there are $\binom{6}{2}=15$ pairwise tests: at the 5% level, some would look significant just by chance. We therefore apply **Holm's correction**, which controls the probability of making at least one false discovery among the 15 tests.

- DeLong, DeLong and Clarke-Pearson (1988). _Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach_.
- Sun and Xu (2014). _Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves_.
- Holm (1979). _A Simple Sequentially Rejective Multiple Test Procedure_.
```

### Cell 12 · Code cell

```python
def delong_covariance(y_true, predictions):
    # AUC of each model (one column of `predictions` per model) and the DeLong covariance matrix of the AUCs.
    #
    # The AUC is the probability that a random gamma gets a higher score than a random hadron.
    # DeLong's method looks at each event separately:
    #   - v10: for each gamma, the share of hadrons with a lower score
    #   - v01: for each hadron, the share of gammas with a higher score
    # The AUC is the mean of v10, and its variance comes from the variances of v10 and v01.
    # We get these shares from ranks (Sun & Xu, 2014) instead of comparing every gamma with every
    # hadron: same result, but a few MB of memory instead of more than 1 GB.
    positive = predictions[y_true == 1]   # scores of the gammas
    negative = predictions[y_true == 0]   # scores of the hadrons
    m, n = len(positive), len(negative)

    # rankdata gives tied scores their average rank, which counts a tie as 1/2
    pooled_ranks = rankdata(np.vstack([positive, negative]), axis=0)
    v10 = (pooled_ranks[:m] - rankdata(positive, axis=0)) / n
    v01 = 1 - (pooled_ranks[m:] - rankdata(negative, axis=0)) / m

    aucs = v10.mean(axis=0)
    covariance = np.atleast_2d(np.cov(v10, rowvar=False)) / m + np.atleast_2d(np.cov(v01, rowvar=False)) / n
    return aucs, covariance


def delong_test(aucs, covariance, i, j):
    # Two-sided DeLong test of H0: "model i and model j have the same AUC". Returns (z, p-value).
    difference = aucs[i] - aucs[j]
    variance = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
    z = difference / np.sqrt(variance)
    return z, 2 * norm.sf(abs(z))
```

### Cell 13 · Code cell

```python
model_names = list(all_predictions)
predictions = np.column_stack([all_predictions[name] for name in model_names])   # one column per model

aucs, covariance = delong_covariance(y_test, predictions)
assert np.allclose(aucs, [auc_results[name] for name in model_names])   # same AUCs as scikit-learn

# 95% confidence interval of each AUC
auc_se = np.sqrt(np.diag(covariance))
auc_ci = pd.DataFrame(
    {"AUC": aucs, "95% CI low": aucs - 1.96 * auc_se, "95% CI high": aucs + 1.96 * auc_se},
    index=model_names,
)
display(auc_ci.sort_values("AUC", ascending=False).round(4))
```

### Cell 14 · Text cell

```markdown
The confidence intervals are narrow (about ±0.007 for the best models, ±0.012 for the logistic regression), thanks to the 5,706 test events. The intervals of the random forest (0.926–0.940) and of gradient boosting (0.922–0.936) overlap largely.
```

### Cell 15 · Code cell

```python
# DeLong test for every pair of models: 6 models -> 15 tests
rows = []
for i, j in combinations(range(len(model_names)), 2):
    z, p_value = delong_test(aucs, covariance, i, j)
    rows.append({"Model 1": model_names[i], "Model 2": model_names[j],
                 "AUC difference": aucs[i] - aucs[j], "z": z, "p-value": p_value})
delong_results = pd.DataFrame(rows)

# Holm's correction for the 15 tests
reject, p_holm, _, _ = multipletests(delong_results["p-value"], alpha=0.05, method="holm")
delong_results["Holm p-value"] = p_holm
delong_results["Significant"] = reject

display(delong_results.sort_values("Holm p-value").round({"AUC difference": 4, "z": 2}))
```

### Cell 16 · Text cell

```markdown
After Holm's correction (α = 5%):
- the logistic regression is significantly worse than every other model, and the one with second-order terms is significantly worse than the SVM, the random forest and gradient boosting;
- the random forest is significantly better than the SVM and the MLP;
- the differences random forest vs gradient boosting, SVM vs gradient boosting and SVM vs MLP are not significant.

DeLong's test only accounts for the randomness of the test set, not for the randomness of the training (we use a single train/test split).
```
