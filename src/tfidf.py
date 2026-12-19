from collections import Counter
import re

import numpy as np

from .data import normalize_text

TOKEN_PATTERN = re.compile(r"\b\w\w+\b")

TF_FORMULAS = {
    "log": lambda f, length, top: 1 + np.log(f),
    "raw": lambda f, length, top: float(f),
    "binary": lambda f, length, top: 1.0,
    "length": lambda f, length, top: f / length,
    "augmented": lambda f, length, top: 0.5 + 0.5 * f / top,
}

IDF_FORMULAS = {
    "smooth": lambda n, df: np.log((1 + n) / (1 + df)) + 1,
    "plain": lambda n, df: np.log(n / df),
    "prob": lambda n, df: np.log((n - df) / df),
    "none": lambda n, df: np.ones_like(df),
}


def tokenize(text):
    return TOKEN_PATTERN.findall(normalize_text(text))


class TfidfVectorizer:
    def __init__(self, max_features=1000, min_df=2, tf="log", idf="smooth"):
        self.max_features = max_features
        self.min_df = min_df
        self.tf = tf
        self.idf = idf

    def fit(self, texts):
        documents = [tokenize(text) for text in texts]
        df = Counter(word for doc in documents for word in set(doc))
        total = Counter(word for doc in documents for word in doc)
        candidates = sorted(word for word in df if df[word] >= self.min_df)
        kept = sorted(candidates, key=lambda word: -total[word])[:self.max_features]
        self.vocabulary_ = {word: j for j, word in enumerate(sorted(kept))}
        doc_freq = np.array([df[word] for word in self.vocabulary_], dtype=float)
        self.idf_ = IDF_FORMULAS[self.idf](len(documents), doc_freq)
        return self

    def transform(self, texts):
        tf_formula = TF_FORMULAS[self.tf]
        X = np.zeros((len(texts), len(self.vocabulary_)))
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            length, top = sum(counts.values()), max(counts.values(), default=1)
            for word, f in counts.items():
                if word in self.vocabulary_:
                    X[i, self.vocabulary_[word]] = tf_formula(f, length, top)
        X *= self.idf_
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms == 0, 1, norms)

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

    def feature_names(self):
        return list(self.vocabulary_)
