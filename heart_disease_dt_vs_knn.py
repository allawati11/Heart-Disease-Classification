"""COMP 30043: Decision Tree vs KNN on the UCI Heart Disease dataset.
Run: python heart_disease_dt_vs_knn.py
Optional: python heart_disease_dt_vs_knn.py path/to/heart_disease_uci.csv
Requires pandas, numpy, matplotlib and scikit-learn.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from matplotlib.backends.backend_pdf import PdfPages

# Use the public CSV mirror of the four-centre UCI dataset.
URL = ("https://raw.githubusercontent.com/aarishasifkhan/"
       "HeartDiseaseProject/main/heart_disease_uci.csv")
source = sys.argv[1] if len(sys.argv) > 1 else URL
out = Path("heart_disease_outputs")
out.mkdir(exist_ok=True)
df = pd.read_csv(source)
df = df.rename(columns={"thalch": "thalach"})
print("Raw shape:", df.shape)

# Define the binary target; exclude record ID and hospital identifier.
y = (df["num"] > 0).astype(int)
X = df.drop(columns=["id", "dataset", "num"]).copy()
continuous = ["age", "trestbps", "chol", "thalach", "oldpeak"]
numeric = continuous + ["ca"]
categorical = [c for c in X.columns if c not in numeric]
print("Original missing values:\n", X.isna().sum().to_string())
print("Invalid zero values:\n", (X[["trestbps", "chol"]] == 0).sum())
# Clinical measurements of zero in these two fields are treated as missing.
X[["trestbps", "chol"]] = X[["trestbps", "chol"]].replace(0, np.nan)
# Consistent categorical types; preserve missing entries for imputation.
for col in categorical:
    X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan)
print("Class counts:", y.value_counts().sort_index().to_dict())

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Training:", len(Xtr), "Test:", len(Xte))

# Estimate outlier bounds only on the data passed to fit.
class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(arr, [25, 75], axis=0)
        self.low_ = q1 - 1.5 * (q3 - q1)
        self.high_ = q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

# Each pipeline is fitted within each CV fold, not on the test data.
def preprocessor():
    cont = Pipeline([("clip", IQRClipper()),
                     ("impute", SimpleImputer(strategy="median"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OrdinalEncoder(handle_unknown="use_encoded_value",
                                              unknown_value=-1))])
    return ColumnTransformer([("continuous", cont, continuous),
                              ("ca", SimpleImputer(strategy="median"), ["ca"]),
                              ("categories", cat, categorical)])

dt = Pipeline([("prep", preprocessor()),
               ("model", DecisionTreeClassifier(criterion="entropy",
                                                random_state=42))])
knn = Pipeline([("prep", preprocessor()), ("scale", StandardScaler()),
                ("model", KNeighborsClassifier(metric="euclidean"))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
dt_search = GridSearchCV(dt, {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                              "model__min_samples_leaf": [1, 2, 5, 10]},
                        cv=cv, scoring="accuracy", n_jobs=1)
knn_search = GridSearchCV(knn, {"model__n_neighbors": list(range(1, 21))},
                         cv=cv, scoring="accuracy", n_jobs=1)
dt_search.fit(Xtr, ytr)
knn_search.fit(Xtr, ytr)

rows = []
predictions = {}
for name, search in [("Decision Tree", dt_search), ("KNN", knn_search)]:
    pred = search.predict(Xte)
    predictions[name] = pred
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                 "Accuracy": accuracy_score(yte, pred),
                 "Precision": precision_score(yte, pred),
                 "Recall": recall_score(yte, pred),
                 "Specificity": tn / (tn + fp),
                 "F1": f1_score(yte, pred),
                 "CV mean": search.best_score_,
                 "CV SD": search.cv_results_["std_test_score"][search.best_index_]})
    print(name, "best parameters:", search.best_params_)
results = pd.DataFrame(rows)
print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
results.to_csv(out / "metrics.csv", index=False)
names = continuous + ["ca"] + categorical
tree = dt_search.best_estimator_.named_steps["model"]
root = names[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else "leaf"
print("Root feature:", root, "threshold:", tree.tree_.threshold[0])

# Produce authentic output figures and a PDF for the GitHub requirement.
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 140})
with PdfPages(out / "model_outputs.pdf") as pdf:
    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=200, bbox_inches="tight")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    k = np.array([int(v) for v in knn_search.cv_results_["param_model__n_neighbors"]])
    means = knn_search.cv_results_["mean_test_score"] * 100
    sd = knn_search.cv_results_["std_test_score"] * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k, means, marker="o", color="#185A8D")
    ax.fill_between(k, means-sd, means+sd, alpha=.14, color="#185A8D")
    best_k = knn_search.best_params_["model__n_neighbors"]
    ax.scatter(best_k, means[k == best_k], s=90, color="#D07831", zorder=4,
               label=f"Best k = {best_k}")
    ax.set(xlabel="Number of neighbours (k)", ylabel="CV accuracy (%)",
           title="KNN: five-fold training-set cross-validation",
           xticks=np.arange(1, 21))
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    save(fig, "knn_cv")

    fig, ax = plt.subplots(figsize=(12, 5))
    # Show the top levels if the selected tree is large.
    plot_tree(tree, feature_names=names, class_names=["No disease", "Disease"],
              filled=True, rounded=True, max_depth=2, fontsize=8, ax=ax)
    ax.set_title("Decision Tree: top levels of the selected model")
    save(fig, "decision_tree")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, (name, pred) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            yte, pred, labels=[0, 1], display_labels=["No disease", "Disease"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
    fig.tight_layout()
    save(fig, "confusion_matrices")

    clip = IQRClipper().fit(Xtr[continuous])
    clipped = clip.transform(Xtr[continuous])
    counts = ((Xtr[continuous] < clip.low_) |
              (Xtr[continuous] > clip.high_)).sum()
    print("Training outlier counts:", counts.to_dict())
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.2))
    for j, col in enumerate(continuous):
        before = Xtr[col].dropna().to_numpy()
        after = clipped[:, j]
        axes[j].boxplot([before, after[~np.isnan(after)]],
                        tick_labels=["Before", "After"], showfliers=True)
        axes[j].set_title(col)
        axes[j].tick_params(axis="x", labelrotation=30)
    fig.suptitle("Training data: IQR clipping of continuous features")
    fig.tight_layout()
    save(fig, "boxplots")

    fig, ax = plt.subplots(figsize=(8, 4))
    metrics = ["Accuracy", "Precision", "Recall", "Specificity", "F1"]
    x = np.arange(len(metrics))
    for i, row in results.iterrows():
        ax.bar(x + (i - .5)*.36, row[metrics].astype(float)*100,
               width=.36, label=row["Model"], color=["#185A8D","#D07831"][i])
    ax.set(xticks=x, xticklabels=metrics, ylabel="Score (%)", ylim=(0, 100),
           title="Held-out test-set comparison")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    save(fig, "comparison")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    ax.set_title("Recorded experimental outputs", fontsize=16, pad=20)
    labels = ["Model", "TN", "FP", "FN", "TP", "Accuracy", "Precision",
              "Recall", "Specificity", "F1", "CV mean", "CV SD"]
    data = [[str(r[c]) if c=="Model" else (f"{r[c]:.0f}" if c in ["TN","FP","FN","TP"]
             else f"{r[c]:.4f}") for c in labels] for _,r in results.iterrows()]
    table = ax.table(cellText=data,colLabels=labels,loc="center",cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 2)
    ax.text(.03,.2,f"Raw dataset: {df.shape}; train: {len(Xtr)}; test: {len(Xte)}\n"
            f"DT: {dt_search.best_params_}\nKNN: {knn_search.best_params_}\n"
            f"Root feature: {root}; threshold: {tree.tree_.threshold[0]:.3f}",
            transform=ax.transAxes, fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
