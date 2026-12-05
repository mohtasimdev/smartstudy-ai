"""EDA + training + evaluation of the priority model.
Run:  python ml/train.py   (after python ml/make_dataset.py)"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "documentation" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

FEATURES = ["difficulty", "days_remaining", "quiz_score", "completion", "importance"]
LABELS = ["High", "Medium", "Low"]

# ───────────── 1. Load + EDA ─────────────
df = pd.read_csv(ROOT / "dataset" / "study_priority_data.csv")
print("Shape:", df.shape)
print("\nMissing values per column:\n", df.isna().sum())
print("\nClass counts:\n", df["priority"].value_counts())
print("\nSummary statistics:\n", df[FEATURES].describe().round(2))

plt.figure(figsize=(5, 3.5))
sns.countplot(data=df, x="priority", order=LABELS, hue="priority", palette="Purples_r", legend=False)
plt.title("Class distribution"); plt.tight_layout(); plt.savefig(FIG / "class_distribution.png", dpi=150); plt.close()

df[FEATURES].hist(figsize=(10, 6), bins=20, color="#A855F7")
plt.tight_layout(); plt.savefig(FIG / "feature_histograms.png", dpi=150); plt.close()

corr = df[FEATURES].assign(priority_level=df["priority"].map({"Low": 0, "Medium": 1, "High": 2})).corr()
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Purples")
plt.title("Correlation heatmap"); plt.tight_layout(); plt.savefig(FIG / "correlation_heatmap.png", dpi=150); plt.close()

# ───────────── 2. Split (stratified, reproducible). Imputing happens INSIDE the pipeline,
# so it is fitted on training data only -> no data leakage. ─────────────
X, y = df[FEATURES], df["priority"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")


def scores(name, model):
    pred = model.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    return {"model": name, "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision_macro": round(p, 4), "recall_macro": round(r, 4), "f1_macro": round(f, 4)}


# ───────────── 3. Baselines ─────────────
dummy = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DummyClassifier(strategy="most_frequent"))]).fit(X_train, y_train)
logreg = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                   ("m", LogisticRegression(max_iter=1000))]).fit(X_train, y_train)

# ───────────── 4. Random Forest + small grid search (cross-validation on TRAIN only) ─────────────
pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                 ("rf", RandomForestClassifier(random_state=42, class_weight="balanced"))])
grid = GridSearchCV(pipe, {"rf__n_estimators": [100, 200], "rf__max_depth": [4, 6, 8],
                           "rf__min_samples_leaf": [5, 10, 20]},
                    cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro", n_jobs=-1)
grid.fit(X_train, y_train)
best = grid.best_estimator_
print("\nBest parameters:", grid.best_params_)

cv = cross_val_score(best, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
train_acc = accuracy_score(y_train, best.predict(X_train))
results = [scores("Baseline (most frequent)", dummy), scores("Logistic Regression", logreg), scores("Random Forest", best)]

print("\n=== Test-set comparison ===")
print(pd.DataFrame(results).to_string(index=False))
print(f"\nRandom Forest: train accuracy={train_acc:.3f} | CV accuracy={cv.mean():.3f} +/- {cv.std():.3f}"
      " (a big train-vs-test gap would mean overfitting)")

pred = best.predict(X_test)
report = classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)
print("\n", classification_report(y_test, pred, labels=LABELS, zero_division=0))
cm = confusion_matrix(y_test, pred, labels=LABELS)
print("Confusion matrix (rows=true, cols=predicted; order High, Medium, Low):\n", cm)

ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Purples", colorbar=False)
plt.title("Random Forest - confusion matrix (test set)"); plt.tight_layout()
plt.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close()

imp = pd.Series(best.named_steps["rf"].feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(color="#A855F7", figsize=(6, 3.5)); plt.title("Feature importance")
plt.tight_layout(); plt.savefig(FIG / "feature_importance.png", dpi=150); plt.close()

# ───────────── 5. Save model + metrics (all numbers are REAL outputs of this run) ─────────────
joblib.dump(best, ROOT / "models" / "priority_model.joblib")
metrics = {
    "rows": len(df), "train_rows": len(X_train), "test_rows": len(X_test),
    "class_counts": df["priority"].value_counts().to_dict(),
    "best_params": grid.best_params_, "comparison": results,
    "rf_train_accuracy": round(train_acc, 4), "rf_cv_accuracy_mean": round(cv.mean(), 4),
    "rf_cv_accuracy_std": round(cv.std(), 4),
    "per_class": {k: {m: round(v, 4) for m, v in report[k].items()} for k in LABELS},
    "confusion_matrix_High_Medium_Low": cm.tolist(),
    "feature_importance": {k: round(float(v), 4) for k, v in imp.items()},
    "sklearn_version": sklearn.__version__,
}
(ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("\nSaved models/priority_model.joblib and models/metrics.json. Figures are in documentation/figures/")
