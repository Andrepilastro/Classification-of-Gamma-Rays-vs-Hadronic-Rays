# Part 2 — Train/test split and cross-validation

This part divides the data into a training set and a test set, and defines the cross-validation folds used to choose the hyperparameters of every model.

**How to read this file.** Each block below is one cell of the notebook, in order: `python` blocks are code cells, `markdown` blocks are text cells. The complete notebook with all four parts is `main.ipynb`.

### Cell 1 · Text cell

```markdown
## 2. Train/test split and cross-validation

We keep 30% of the events aside as a **test set**: it is used only once, at the end, to compare the models. The split is stratified (same share of gammas in both sets) and shuffled, which is essential because the original file is sorted by class (all the gammas come first).

The hyperparameters of each model are chosen by **5-fold cross-validation on the training set only**, with the same folds for every model, so that the comparison is fair.
```

### Cell 2 · Code cell

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, stratify=y, random_state=SEED   # the data are shuffled before splitting
)

# scikit-learn wants the labels as a simple 1-D array
y_train = np.asarray(y_train).ravel()
y_test = np.asarray(y_test).ravel()

print("Training set:", X_train.shape, "- share of gammas:", round(y_train.mean(), 4))
print("Test set:    ", X_test.shape, "- share of gammas:", round(y_test.mean(), 4))

# The same 5 folds for every model
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
```

### Cell 3 · Text cell

```markdown
13,314 training events and 5,706 test events, with 64.8% of gammas in both.
```
