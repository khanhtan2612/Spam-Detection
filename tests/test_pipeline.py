from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.pipeline import SAVED_METHODS, SpamPipeline, load_pipeline, save_pipeline
from src.predict import predict_message
from src.train import choose_k, choose_shrinkage

TRAIN_TEXTS = [
    "meeting project lunch tomorrow team", "meeting project report tomorrow team",
    "meeting project lunch today friend", "meeting project report today friend",
    "family dinner home tonight friend", "family dinner home tomorrow team",
    "free prize claim cash winner", "free prize claim money winner",
    "free reward claim cash offer", "free reward claim money offer",
    "win cash reward call offer", "win money prize call winner",
]
TRAIN_LABELS = ["ham"] * 6 + ["spam"] * 6
VALIDATION_TEXTS = ["validationonly meeting project lunch", "validationonly free prize claim"]


def fitted(method):
    k = 2 if method in ("svd", "pca") else None
    return SpamPipeline(method, k, shrinkage=1.0).fit(TRAIN_TEXTS, TRAIN_LABELS)


class PipelineTests(unittest.TestCase):
    def test_four_pipelines_learn_toy_data(self):
        for method in ("baseline", "svd", "pca", "lda"):
            with self.subTest(method=method):
                model = fitted(method)
                np.testing.assert_array_equal(model.predict(VALIDATION_TEXTS), [0, 1])
                p = model.predict_proba(VALIDATION_TEXTS)
                self.assertTrue(np.all((p > 0) & (p < 1)))

    def test_lda_pipeline_gives_one_feature_learned_from_train_only(self):
        model = fitted("lda")
        direction = model.reducer.direction_.copy()
        self.assertEqual(model.features(VALIDATION_TEXTS).shape, (2, 1))
        np.testing.assert_array_equal(model.reducer.direction_, direction)
        z = model.features(TRAIN_TEXTS).ravel()
        self.assertAlmostEqual(np.mean(z ** 2), 1.0)

    def test_predicting_validation_does_not_change_learned_parameters(self):
        model = fitted("pca")
        vocabulary, mean = dict(model.vectorizer.vocabulary_), model.reducer.mean_.copy()
        model.predict(VALIDATION_TEXTS)
        self.assertNotIn("validationonly", model.vectorizer.vocabulary_)
        self.assertEqual(model.vectorizer.vocabulary_, vocabulary)
        np.testing.assert_array_equal(model.reducer.mean_, mean)
        X_train = model.vectorizer.transform(TRAIN_TEXTS)
        np.testing.assert_allclose(model.reducer.mean_, X_train.mean(axis=0))

    def test_save_and_load_give_same_probabilities(self):
        for method in SAVED_METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                model = fitted(method)
                save_pipeline(model, Path(folder) / method)
                restored = load_pipeline(Path(folder) / method)
                np.testing.assert_array_equal(model.predict_proba(VALIDATION_TEXTS),
                                              restored.predict_proba(VALIDATION_TEXTS))
                if model.reducer is not None:
                    self.assertEqual(model.reducer.score(), restored.reducer.score())

    def test_tfidf_options_reach_vectorizer(self):
        model = SpamPipeline("baseline", tf="binary", idf="none").fit(TRAIN_TEXTS, TRAIN_LABELS)
        np.testing.assert_array_equal(model.vectorizer.idf_, 1.0)
        self.assertEqual(model.vectorizer.tf, "binary")

    def test_predict_message(self):
        result = predict_message(fitted("svd"), "free prize claim now")
        self.assertEqual(result["prediction"], "spam")
        with self.assertRaises(ValueError):
            predict_message(fitted("svd"), "   ")


class ChooseKTests(unittest.TestCase):
    def test_best_validation_macro_f1_and_ties_choose_smaller_k(self):
        validation = pd.DataFrame([
            {"method": "pca", "k": 100, "macro_f1": 0.90},
            {"method": "pca", "k": 50, "macro_f1": 0.90},
            {"method": "pca", "k": 10, "macro_f1": 0.80},
            {"method": "svd", "k": 10, "macro_f1": 0.99},
            {"method": "svd", "k": 50, "macro_f1": 0.89},
        ])
        self.assertEqual(choose_k(validation, "pca"), 50)
        self.assertEqual(choose_k(validation, "svd"), 10)

    def test_k_within_tolerance_of_best_wins_if_smaller(self):
        validation = pd.DataFrame([
            {"method": "svd", "k": 100, "macro_f1": 0.9000},
            {"method": "svd", "k": 200, "macro_f1": 0.9015},
            {"method": "svd", "k": 300, "macro_f1": 0.9030},
            {"method": "pca", "k": 100, "macro_f1": 0.9000},
            {"method": "pca", "k": 200, "macro_f1": 0.9050},
        ])
        self.assertEqual(choose_k(validation, "svd"), 200)
        self.assertEqual(choose_k(validation, "pca"), 200)
        self.assertEqual(choose_k(validation, "svd", tolerance=0.0), 300)

    def test_shrinkage_within_tolerance_chooses_largest(self):
        validation = pd.DataFrame([
            {"method": "lda", "shrinkage": 0.1, "macro_f1": 0.95},
            {"method": "lda", "shrinkage": 1.0, "macro_f1": 0.949},
            {"method": "lda", "shrinkage": 10.0, "macro_f1": 0.94},
            {"method": "svd", "shrinkage": None, "macro_f1": 0.99},
        ])
        self.assertEqual(choose_shrinkage(validation), 1.0)


if __name__ == "__main__":
    unittest.main()
