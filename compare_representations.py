import argparse
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from text_features import build_vectorizers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="examples/names-by-nationality.csv")
    ap.add_argument("--text-col", default="name")
    ap.add_argument("--label-col", default="nationality")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    warnings.filterwarnings("ignore")

    df = pd.read_csv(args.data).dropna(subset=[args.text_col, args.label_col])
    df = df.drop_duplicates(subset=[args.text_col, args.label_col])
    if args.n:
        df = df.sample(n=min(args.n, len(df)), random_state=42)

    texts = df[args.text_col].astype(str).str.replace(r"<[^>]+>", " ", regex=True)
    labels = df[args.label_col].astype(str)

    print("=" * 60)
    print(f"  Same classifier, different representations — {len(df)} rows")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, vectorizer in build_vectorizers().items():
        model = make_pipeline(vectorizer, LogisticRegression(C=10, max_iter=3000))
        start = time.time()
        scores = cross_val_score(model, texts, labels, cv=cv, scoring="accuracy")
        rows.append({
            "representation": name,
            "accuracy":       round(float(scores.mean()), 3),
            "std":            round(float(scores.std()), 3),
            "seconds":        round(time.time() - start, 1),
        })
        print(f"{name:<15} accuracy {scores.mean():.3f} ± {scores.std():.3f}")

    rows.sort(key=lambda row: row["accuracy"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = ["#6a3fb5" if row is rows[-1] else "#b9a3e3" for row in rows]
    ax.barh([row["representation"] for row in rows], [row["accuracy"] for row in rows], color=colors,
            xerr=[row["std"] for row in rows], ecolor="#888888")
    for i, row in enumerate(rows):
        ax.text(row["accuracy"] + 0.02, i, f"{row['accuracy']:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("5-fold CV accuracy (logistic regression)")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig("assets/representations.png", dpi=150)

    json.dump(rows, open("assets/representations.json", "w"), indent=2)
    print("Saved : assets/representations.png")


if __name__ == "__main__":
    main()
