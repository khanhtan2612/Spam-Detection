import json
from pathlib import Path

import numpy as np

from .decomposition import LDA, PCA, TruncatedSVD
from .logistic import LogisticRegressionGD
from .tfidf import TfidfVectorizer

SEED = 42
MAX_FEATURES = 1000
MIN_DF = 2
K_VALUES = (10, 20, 50, 100, 150, 200, 300, 400, 500)
SHRINKAGE_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
TOLERANCE = 0.002
METHODS = ("baseline", "svd", "pca", "lda")
SAVED_METHODS = ("baseline", "svd", "pca")


def to_binary(labels):
    return (np.asarray(labels) == "spam").astype(int)


def make_reducer(method, k=None, shrinkage=None):
    if method == "svd":
        return TruncatedSVD(k, seed=SEED)
    if method == "pca":
        return PCA(k, seed=SEED)
    if method == "lda":
        return LDA(shrinkage)
    return None


class SpamPipeline:
    def __init__(self, method="baseline", k=None, shrinkage=None, tf="log", idf="smooth"):
        if method not in METHODS:
            raise ValueError(f"method phải là một trong {METHODS}")
        self.method, self.k, self.shrinkage = method, k, shrinkage
        self.vectorizer = TfidfVectorizer(MAX_FEATURES, MIN_DF, tf, idf)
        self.reducer = make_reducer(method, k, shrinkage)
        self.classifier = LogisticRegressionGD()

    def features(self, texts):
        X = self.vectorizer.transform(texts)
        return X if self.reducer is None else self.reducer.transform(X)

    def fit(self, texts, labels):
        y = to_binary(labels)
        X = self.vectorizer.fit_transform(texts)
        if self.reducer is not None:
            X = self.reducer.fit_transform(X, y)
        self.classifier.fit(X, y)
        return self

    def predict_proba(self, texts):
        return self.classifier.predict_proba(self.features(texts))

    def predict(self, texts):
        return self.classifier.predict(self.features(texts))

    def score(self, texts, labels):
        return self.classifier.score(self.features(texts), to_binary(labels))


def save_pipeline(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"idf": model.vectorizer.idf_, "w": model.classifier.w, "b": model.classifier.b}
    if model.reducer is not None:
        arrays["components"] = model.reducer.components_
        arrays["singular_values"] = model.reducer.singular_values_
        arrays["total_energy"] = model.reducer.total_energy_
    if model.method == "pca":
        arrays["mean"] = model.reducer.mean_
        arrays["explained_variance"] = model.reducer.explained_variance_
    np.savez(path.with_suffix(".npz"), **arrays)
    info = {"method": model.method, "k": model.k, "vocabulary": model.vectorizer.feature_names()}
    path.with_suffix(".json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")


def load_pipeline(path):
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    arrays = np.load(path.with_suffix(".npz"))
    model = SpamPipeline(info["method"], info["k"])
    model.vectorizer.vocabulary_ = {word: j for j, word in enumerate(info["vocabulary"])}
    model.vectorizer.idf_ = arrays["idf"]
    if model.reducer is not None:
        model.reducer.components_ = arrays["components"]
        model.reducer.singular_values_ = arrays["singular_values"]
        model.reducer.total_energy_ = float(arrays["total_energy"])
    if model.method == "pca":
        model.reducer.mean_ = arrays["mean"]
        model.reducer.explained_variance_ = arrays["explained_variance"]
    model.classifier.w, model.classifier.b = arrays["w"], float(arrays["b"])
    return model
