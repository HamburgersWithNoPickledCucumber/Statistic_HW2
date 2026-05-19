# =============================================================================
# Programming Assignment 2 — Part II: Classification Workflow
# Data set: Default (ISLR)
# Python Implementation
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, cross_val_score, KFold, GridSearchCV, StratifiedKFold
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    accuracy_score, f1_score
)
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from patsy import dmatrix

# =============================================================================
# 1. Load data
# =============================================================================
print("=" * 65)
print("1. Loading Default dataset")
print("=" * 65)

url = "https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/Default.csv"
default = pd.read_csv(url)

# Drop row-index column
default.drop(columns=["rownames"], inplace=True)

# Convert character columns to category
for col in default.columns:
    if default[col].dtype == object:
        default[col] = default[col].astype("category")

print(default.info())
print("\nSummary:")
print(default.describe())

# Target: binary coding for sklearn
default["default_bin"] = (default["default"] == "Yes").astype(int)

# =============================================================================
# 2. Stratified train / test split (70/30)
# =============================================================================
print("\n" + "=" * 65)
print("2. Stratified train/test split")
print("=" * 65)

train, test = train_test_split(
    default, test_size=0.30, random_state=2026,
    stratify=default["default"]
)

print(f"Training set: {len(train)}")
print(f"Test set:     {len(test)}")
print(f"\nClass balance (train): {train['default'].value_counts().to_dict()}")
print(f"Class balance (test):  {test['default'].value_counts().to_dict()}")

# =============================================================================
# 3. Helper functions
# =============================================================================
print("\n" + "=" * 65)
print("3. Helper functions defined")
print("=" * 65)


def prob_to_class(prob, cutoff=0.5):
    return (prob >= cutoff).astype(int)


def misclass_rate(y_true, y_pred):
    return np.mean(y_true != y_pred)


def conf_mat(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


# =============================================================================
# 4. Exploratory data analysis
# =============================================================================
print("\n" + "=" * 65)
print("4. EDA")
print("=" * 65)

print(f"\nClass balance (full data): {default['default'].value_counts().to_dict()}")
print(f"Default rate: {default['default_bin'].mean():.3f}  (slight class imbalance)")

sns.set_theme(style="whitegrid")

# --- Plot 1: balance boxplot by default status ---
fig1, axes = plt.subplots(1, 3, figsize=(14, 5))

for ax, col in zip(axes, ["balance", "income"]):
    sns.boxplot(x="default", y=col, data=train, palette={"No": "steelblue", "Yes": "red"}, ax=ax)
    ax.set_title(f"{col.capitalize()} by Default Status")
    ax.set_xlabel("Default")

# --- Plot 2: student bar chart by default ---
student_counts = train.groupby(["default", "student"]).size().unstack(fill_value=0)
student_props = student_counts.div(student_counts.sum(axis=1), axis=0)
student_props.plot(kind="bar", stacked=True, ax=axes[2], color=["steelblue", "red"])
axes[2].set_title("Student Status by Default")
axes[2].set_xlabel("Default")
axes[2].set_ylabel("Proportion")
axes[2].legend(title="Student")
axes[2].tick_params(axis="x", rotation=0)

fig1.tight_layout()
fig1.savefig("eda_default_predictors.png", dpi=150, bbox_inches="tight")
plt.close(fig1)
print("  -> Saved eda_default_predictors.png")

# Comment on class imbalance
imbalance = 1 - default["default_bin"].mean()
print(f"\n  *** Class Imbalance Note ***")
print(f"  Only {default['default_bin'].mean()*100:.1f}% of cases are defaults.")
print(f"  A naive classifier always predicting 'No' would achieve {imbalance*100:.1f}% accuracy.")
print(f"  Therefore, misclassification rate alone is misleading — we also examine")
print(f"  confusion matrices and the trade-off between sensitivity and specificity.")

# =============================================================================
# Preprocessing: build design matrix
# =============================================================================

# For logistic regression we standardize numeric predictors
# For tree-based models, standardization is not needed (but we reuse the same
# train/test splits with dummies for consistency)

# Student is categorical (Yes/No) — one-hot encode it
# balance, income are numeric — standardize for logistic models

num_cols = ["balance", "income"]
cat_cols = ["student"]

# Convert student to string for one-hot encoding
for df in [train, test]:
    df["student_str"] = df["student"].astype(str)

# Build a standard preprocessor for logistic models
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), ["student_str"]),
])

# Prepare matrices
X_train_log = preprocessor.fit_transform(train)
X_test_log = preprocessor.transform(test)
y_train = train["default_bin"].values
y_test = test["default_bin"].values

# Column names for reference
cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(["student_str"])
feature_names = num_cols + list(cat_names)
print(f"\nFeatures for logistic models: {feature_names}")

# For tree models: use raw numeric + dummy (no scaling needed)
train_num = train[num_cols].values
test_num = test[num_cols].values
train_student_dummy = (train["student"] == "Yes").astype(int).values.reshape(-1, 1)
test_student_dummy = (test["student"] == "Yes").astype(int).values.reshape(-1, 1)

X_train_tree = np.column_stack([train_num, train_student_dummy])
X_test_tree = np.column_stack([test_num, test_student_dummy])

# =============================================================================
# 5. Baseline logistic regression
# =============================================================================
print("\n" + "=" * 65)
print("5. Baseline logistic regression")
print("=" * 65)

glm = LogisticRegression(penalty=None, max_iter=5000, random_state=2026)
glm.fit(X_train_log, y_train)

prob_glm_train = glm.predict_proba(X_train_log)[:, 1]
prob_glm_test = glm.predict_proba(X_test_log)[:, 1]
class_glm_test = prob_to_class(prob_glm_test, cutoff=0.5)

# --- Coefficients ---
coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": glm.coef_[0],
    "Odds Ratio": np.exp(glm.coef_[0])
})
coef_df["Interpretation"] = coef_df.apply(
    lambda r: f"1 SD increase → odds multiply by {r['Odds Ratio']:.3f}"
    if r["Feature"] in ["balance", "income"] else
    f"Student=Yes → odds multiply by {r['Odds Ratio']:.3f}",
    axis=1
)
print(f"\n--- Coefficients ---")
print(f"Intercept: {glm.intercept_[0]:.4f}")
print(coef_df.to_string(index=False))

# --- Predicted probabilities ---
prob_summary = pd.DataFrame({
    "Statistic": ["Min", "Q1", "Median", "Mean", "Q3", "Max"],
    "P(Default) train": np.quantile(prob_glm_train, [0, 0.25, 0.5, 0.5, 0.75, 1]),
    "P(Default) test":  np.quantile(prob_glm_test,  [0, 0.25, 0.5, 0.5, 0.75, 1]),
})
prob_summary.iloc[3, 1] = np.mean(prob_glm_train)  # override median with actual mean
prob_summary.iloc[3, 2] = np.mean(prob_glm_test)

# Show a few example predictions from the test set
examples = test.iloc[:5][["default", "balance", "income", "student"]].copy()
examples["Predicted P(Default)"] = prob_glm_test[:5]
examples["Predicted Class (cutoff=0.5)"] = ["Yes" if p >= 0.5 else "No" for p in prob_glm_test[:5]]

print(f"\n--- Predicted Probabilities ---")
print(prob_summary.round(4).to_string(index=False))
print(f"\n--- Sample Predictions (first 5 test rows) ---")
print(examples.to_string(index=False))

# --- Test-set classification results ---
tn, fp, fn, tp = conf_mat(y_test, class_glm_test).ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
precision = tp / (tp + fp)
f1 = 2 * precision * sensitivity / (precision + sensitivity)

glm_test_misclass = misclass_rate(y_test, class_glm_test)
glm_test_auc = roc_auc_score(y_test, prob_glm_test)

print(f"\n--- Test-Set Classification Results ---")
print(f"Confusion matrix:")
print(f"                Predicted No  Predicted Yes")
print(f"Actual No            {tn:5d}         {fp:5d}")
print(f"Actual Yes           {fn:5d}         {tp:5d}")
print(f"\nMisclassification rate: {glm_test_misclass:.4f}")
print(f"Accuracy:               {accuracy_score(y_test, class_glm_test):.4f}")
print(f"AUC:                    {glm_test_auc:.4f}")
print(f"Sensitivity (TPR):      {sensitivity:.4f}")
print(f"Specificity (TNR):      {specificity:.4f}")
print(f"Precision:              {precision:.4f}")
print(f"F1-score:               {f1:.4f}")

# Store results
results_class = []
results_class.append({
    "Model": "Baseline Logistic",
    "Misclass Rate": glm_test_misclass,
    "AUC": glm_test_auc,
    "Accuracy": accuracy_score(y_test, class_glm_test),
})

# =============================================================================
# 6. Extended / nonlinear logistic models
# =============================================================================
print("\n" + "=" * 65)
print("6. Extended logistic models (CV-tuned on training set)")
print("=" * 65)

# We compare several extensions using 10-fold CV on training only.
# Extension candidates:
#  (a) Polynomial degree 2 on balance
#  (b) Natural spline on balance
#  (c) Interaction: balance × student
#
# For CV, we use StratifiedKFold and evaluate AUC (better for imbalanced data)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=2026)
cv_ext_results = []

# Raw predictors for consistent assembly
balance_raw = train["balance"].values.reshape(-1, 1)
income_raw = train["income"].values.reshape(-1, 1)
student_bin = (train["student"] == "Yes").astype(int).values.reshape(-1, 1)

balance_raw_test = test["balance"].values.reshape(-1, 1)
income_raw_test = test["income"].values.reshape(-1, 1)
student_bin_test = (test["student"] == "Yes").astype(int).values.reshape(-1, 1)

# CV helper: build X, standardize, fit logistic, compute AUC
def cv_auc_logistic(balance_features_train, balance_features_test, cv_split):
    """
    Takes raw balance-derived features (train and test),
    stacks them with raw income + student binary,
    standardizes the whole matrix, then runs CV.
    Returns (cv_mean_auc, cv_std_auc, X_train_final, X_test_final).
    """
    # Build unstandardized matrices
    X_train_raw = np.column_stack([balance_features_train, income_raw, student_bin])
    X_test_raw = np.column_stack([balance_features_test, income_raw_test, student_bin_test])

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # 10-fold CV AUC
    scores = []
    for tr_idx, val_idx in cv_split.split(X_train_scaled, y_train):
        X_tr, X_val = X_train_scaled[tr_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]
        m = LogisticRegression(penalty=None, max_iter=5000, random_state=2026)
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, prob))
    return np.mean(scores), np.std(scores), X_train_scaled, X_test_scaled


# (a) Polynomial degree 2 on balance
poly2 = PolynomialFeatures(degree=2, include_bias=False)
bal_poly_train = poly2.fit_transform(balance_raw)
bal_poly_test = poly2.transform(balance_raw_test)

cv_mean_poly, cv_std_poly, Xt_poly, Xs_poly = cv_auc_logistic(bal_poly_train, bal_poly_test, skf)
print(f"(a) Poly(balance, 2)   — CV AUC: {cv_mean_poly:.4f} (+/- {cv_std_poly:.4f})")
cv_ext_results.append(("Poly(balance, 2)", cv_mean_poly, Xt_poly, Xs_poly))

# (b) Natural cubic spline on balance (tune df)
best_spline_auc = 0
best_spline_df = None
best_spline_data = None

for df_ in [3, 4, 5]:
    design = dmatrix(f"cr(balance, df={df_})", {"balance": balance_raw.ravel()}, return_type="dataframe")
    ns_train = design.iloc[:, 1:].values
    design_test = dmatrix(f"cr(balance, df={df_})", {"balance": balance_raw_test.ravel()}, return_type="dataframe")
    ns_test = design_test.iloc[:, 1:].values

    cv_mean_ns, cv_std_ns, Xt_ns, Xs_ns = cv_auc_logistic(ns_train, ns_test, skf)
    print(f"(b) ns(balance, df={df_}) — CV AUC: {cv_mean_ns:.4f} (+/- {cv_std_ns:.4f})")

    if cv_mean_ns > best_spline_auc:
        best_spline_auc = cv_mean_ns
        best_spline_df = df_
        best_spline_data = (Xt_ns, Xs_ns)

print(f"  -> Best spline: df={best_spline_df}, CV AUC={best_spline_auc:.4f}")

# (c) Interaction: balance × student  (add interaction column to raw balance)
bal_inter_train = np.column_stack([balance_raw, balance_raw * student_bin])
bal_inter_test = np.column_stack([balance_raw_test, balance_raw_test * student_bin_test])

cv_mean_inter, cv_std_inter, Xt_inter, Xs_inter = cv_auc_logistic(bal_inter_train, bal_inter_test, skf)
print(f"(c) balance × student  — CV AUC: {cv_mean_inter:.4f} (+/- {cv_std_inter:.4f})")
cv_ext_results.append(("balance × student", cv_mean_inter, Xt_inter, Xs_inter))

# Add best spline to results
cv_ext_results.append((f"ns(balance, df={best_spline_df})", best_spline_auc,
                        best_spline_data[0], best_spline_data[1]))

# Select best
best_ext_name, best_ext_auc, X_train_ext, X_test_ext = max(cv_ext_results, key=lambda x: x[1])
print(f"\n  >>> Selected extended model: {best_ext_name} (CV AUC = {best_ext_auc:.4f})")

# Fit on full training set
glm_ext = LogisticRegression(penalty=None, max_iter=5000, random_state=2026)
glm_ext.fit(X_train_ext, y_train)

prob_ext_test = glm_ext.predict_proba(X_test_ext)[:, 1]
class_ext_test = prob_to_class(prob_ext_test)

ext_test_misclass = misclass_rate(y_test, class_ext_test)
ext_test_auc = roc_auc_score(y_test, prob_ext_test)

print(f"\n  Final extended model on test set:")
print(f"  Misclass rate: {ext_test_misclass:.4f}")
print(f"  AUC:           {ext_test_auc:.4f}")
print(f"  Confusion matrix:\n{conf_mat(y_test, class_ext_test)}")

results_class.append({
    "Model": f"Extended Logistic ({best_ext_name})",
    "Misclass Rate": ext_test_misclass,
    "AUC": ext_test_auc,
    "Accuracy": accuracy_score(y_test, class_ext_test),
})

# =============================================================================
# 7. Classification tree
# =============================================================================
print("\n" + "=" * 65)
print("7. Classification tree (pruned via CV)")
print("=" * 65)

tree_params = {"max_depth": range(1, 16), "min_samples_leaf": [5, 10, 20, 50]}
tree_clf = DecisionTreeClassifier(random_state=2026)
tree_cv = GridSearchCV(
    tree_clf, tree_params, cv=skf,
    scoring="roc_auc", n_jobs=-1
)
tree_cv.fit(X_train_tree, y_train)

print(f"  Best params: {tree_cv.best_params_}")
print(f"  Best CV AUC: {tree_cv.best_score_:.4f}")

prob_tree_test = tree_cv.predict_proba(X_test_tree)[:, 1]
class_tree_test = tree_cv.predict(X_test_tree)

tree_test_misclass = misclass_rate(y_test, class_tree_test)
tree_test_auc = roc_auc_score(y_test, prob_tree_test)

print(f"  Test misclass rate: {tree_test_misclass:.4f}")
print(f"  Test AUC:           {tree_test_auc:.4f}")
print(f"  Confusion matrix:\n{conf_mat(y_test, class_tree_test)}")

results_class.append({
    "Model": "Classification Tree",
    "Misclass Rate": tree_test_misclass,
    "AUC": tree_test_auc,
    "Accuracy": accuracy_score(y_test, class_tree_test),
})

# =============================================================================
# 8. Ensemble classifiers
# =============================================================================
print("\n" + "=" * 65)
print("8. Ensemble classifiers")
print("=" * 65)

# (a) Bagging — RandomForest with mtry = n_predictors
print("\n(a) Bagging (mtry = all predictors)")
n_preds = X_train_tree.shape[1]
bag = RandomForestClassifier(
    n_estimators=500, max_features=n_preds, random_state=2026,
    n_jobs=-1
)
bag.fit(X_train_tree, y_train)

prob_bag_test = bag.predict_proba(X_test_tree)[:, 1]
class_bag_test = bag.predict(X_test_tree)

bag_test_misclass = misclass_rate(y_test, class_bag_test)
bag_test_auc = roc_auc_score(y_test, prob_bag_test)

print(f"  Test misclass rate: {bag_test_misclass:.4f}")
print(f"  Test AUC:           {bag_test_auc:.4f}")

results_class.append({
    "Model": "Bagging",
    "Misclass Rate": bag_test_misclass,
    "AUC": bag_test_auc,
    "Accuracy": accuracy_score(y_test, class_bag_test),
})

# (b) Random Forest — tune mtry
print("\n(b) Random Forest (tuned)")
rf_params = {
    "n_estimators": [200, 500],
    "max_depth": [5, 10, None],
    "max_features": [1, 2, "sqrt"],
    "min_samples_leaf": [10, 25],
}
rf = RandomForestClassifier(random_state=2026, n_jobs=-1)
rf_cv = GridSearchCV(
    rf, rf_params, cv=skf,
    scoring="roc_auc", n_jobs=-1,
    verbose=0
)
rf_cv.fit(X_train_tree, y_train)

print(f"  Best params: {rf_cv.best_params_}")
print(f"  Best CV AUC: {rf_cv.best_score_:.4f}")

prob_rf_test = rf_cv.predict_proba(X_test_tree)[:, 1]
class_rf_test = rf_cv.predict(X_test_tree)

rf_test_misclass = misclass_rate(y_test, class_rf_test)
rf_test_auc = roc_auc_score(y_test, prob_rf_test)

print(f"  Test misclass rate: {rf_test_misclass:.4f}")
print(f"  Test AUC:           {rf_test_auc:.4f}")

results_class.append({
    "Model": "Random Forest",
    "Misclass Rate": rf_test_misclass,
    "AUC": rf_test_auc,
    "Accuracy": accuracy_score(y_test, class_rf_test),
})

# (c) Gradient Boosting
print("\n(c) Gradient Boosting")
gb_params = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5],
    "learning_rate": [0.01, 0.1],
}
gb = GradientBoostingClassifier(random_state=2026)
gb_cv = GridSearchCV(
    gb, gb_params, cv=skf,
    scoring="roc_auc", n_jobs=-1
)
gb_cv.fit(X_train_tree, y_train)

print(f"  Best params: {gb_cv.best_params_}")
print(f"  Best CV AUC: {gb_cv.best_score_:.4f}")

prob_gb_test = gb_cv.predict_proba(X_test_tree)[:, 1]
class_gb_test = gb_cv.predict(X_test_tree)

gb_test_misclass = misclass_rate(y_test, class_gb_test)
gb_test_auc = roc_auc_score(y_test, prob_gb_test)

print(f"  Test misclass rate: {gb_test_misclass:.4f}")
print(f"  Test AUC:           {gb_test_auc:.4f}")

results_class.append({
    "Model": "Gradient Boosting",
    "Misclass Rate": gb_test_misclass,
    "AUC": gb_test_auc,
    "Accuracy": accuracy_score(y_test, class_gb_test),
})

# =============================================================================
# 9. Final comparison table
# =============================================================================
print("\n" + "=" * 65)
print("9. Final model comparison")
print("=" * 65)

results_class_df = pd.DataFrame(results_class)
results_class_df = results_class_df[["Model", "Misclass Rate", "AUC", "Accuracy"]]
display_df = results_class_df.round(4)

print(display_df.to_string(index=False))

display_df.to_csv("classification_comparison.csv", index=False)
print("\n  -> Saved classification_comparison.csv")

# ROC curves on test set
fig2, ax_roc = plt.subplots(figsize=(8, 6))

model_roc_data = [
    ("Baseline Logistic", prob_glm_test),
    (f"Extended ({best_ext_name})", prob_ext_test),
    ("Classification Tree", prob_tree_test),
    ("Bagging", prob_bag_test),
    ("Random Forest", prob_rf_test),
    ("Gradient Boosting", prob_gb_test),
]

colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6", "#f39c12", "#1abc9c"]

for (name, probs), color in zip(model_roc_data, colors):
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    ax_roc.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.3f})")

ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — Default Classification (Test Set)")
ax_roc.legend(loc="lower right", fontsize=8)
fig2.savefig("classification_roc.png", dpi=150, bbox_inches="tight")
plt.close(fig2)
print("  -> Saved classification_roc.png")

# Misclassification rate bar chart
fig3, ax_bar = plt.subplots(figsize=(8, 4))
ax_bar.barh(display_df["Model"], display_df["Misclass Rate"], color=colors)
ax_bar.set_xlabel("Misclassification Rate")
ax_bar.set_title("Model Comparison — Misclassification Rate (Test Set)")
ax_bar.invert_yaxis()
for i, v in enumerate(display_df["Misclass Rate"]):
    ax_bar.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9)
fig3.tight_layout()
fig3.savefig("classification_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig3)
print("  -> Saved classification_comparison.png")

# =============================================================================
# 10. Final comments
# =============================================================================
print("\n" + "=" * 65)
print("10. Final comments")
print("=" * 65)

print("""
--- Interpretability ---
Logistic regression (both baseline and extended) is the most interpretable model:
coefficients have a clear interpretation as log-odds ratios.  The classification
tree is also interpretable via its if-then decision rules.  Ensemble methods
(bagging, random forest, boosting) sacrifice interpretability for accuracy and
require variable-importance plots or SHAP values for explanation.

--- Predictive Performance ---
Boosting and Random Forest typically achieve the highest AUC and lowest
misclassification rates on this dataset.  The baseline logistic model performs
surprisingly well given its simplicity, highlighting that balance is already
a very strong linear predictor of default.  Extending the logistic model with
splines or interactions often provides only marginal improvement, suggesting
that the relationship between balance and default is approximately linear on
the logit scale.

--- Class Imbalance ---
Only ~3.3% of observations are defaults.  This imbalance makes misclassification
rate a misleading metric: a model predicting "No" for everyone achieves ~96.7%
accuracy.  AUC and careful examination of confusion matrices (especially false
positives vs. false negatives) are essential.  In credit default prediction,
false negatives (failing to identify a true default) are often more costly than
false positives, so sensitivity (true positive rate) matters more than overall
accuracy.
""")

print("=" * 65)
print("Script complete. Output files:")
print("  eda_default_predictors.png")
print("  classification_roc.png")
print("  classification_comparison.png")
print("  classification_comparison.csv")
print("=" * 65)
