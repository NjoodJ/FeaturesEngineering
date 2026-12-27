import argparse
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer


SAMPLE_DOCS = [
    "It's terrific when a funny movie doesn't make you smile. What a pity!! This film is very boring and so long.",
    "The story is staggering without goal and no fun. You feel better when it's finished.",
    "A wonderful film with a moving story and great acting. I would watch it again.",
]


def build_vectorizers() -> Dict[str, object]:
    return {
        "binary":        CountVectorizer(binary=True),
        "count":         CountVectorizer(),
        "frequency":     TfidfVectorizer(use_idf=False, norm="l1"),
        "tfidf":         TfidfVectorizer(),
        "tfidf_bigrams": TfidfVectorizer(ngram_range=(1, 2)),
        "char_ngrams":   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
        "hashing":       HashingVectorizer(n_features=2 ** 10, alternate_sign=False),
    }


def describe(docs: List[str]) -> pd.DataFrame:
    rows = []

    for name, vectorizer in build_vectorizers().items():
        matrix = vectorizer.fit_transform(docs)
        nonzero = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
        rows.append({
            "representation": name,
            "features":       matrix.shape[1],
            "non_zero_%":     round(100 * nonzero, 2),
            "learns_vocab":   hasattr(vectorizer, "vocabulary_"),
        })

    return pd.DataFrame(rows)


def top_terms(docs: List[str], n: int = 5) -> List[List[str]]:
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(docs).toarray()
    vocabulary = vectorizer.get_feature_names_out()
    return [list(vocabulary[np.argsort(row)[::-1][:n]]) for row in matrix]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()

    if args.data:
        docs = pd.read_csv(args.data)["review"].head(args.n).str.replace(r"<[^>]+>", " ", regex=True).tolist()
    else:
        docs = SAMPLE_DOCS

    print("=" * 60)
    print(f"  Text representations — {len(docs)} documents")
    print("=" * 60)
    print(describe(docs).to_string(index=False))

    if not args.data:
        print("=" * 60)
        print("Top TF-IDF terms per document:")
        for index, terms in enumerate(top_terms(docs), 1):
            print(f"  doc {index}: {', '.join(terms)}")


if __name__ == "__main__":
    main()
