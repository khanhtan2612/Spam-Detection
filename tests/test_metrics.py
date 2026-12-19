import unittest

import numpy as np

from src.metrics import bootstrap_indices, bootstrap_macro_f1, classification_scores, confusion_matrix

Y_TRUE = [1, 1, 0, 0, 0, 0]
Y_PRED = [1, 0, 1, 0, 0, 0]


class HandExampleTests(unittest.TestCase):
    def test_confusion_matrix(self):
        np.testing.assert_array_equal(confusion_matrix(Y_TRUE, Y_PRED), [[3, 1], [1, 1]])

    def test_scores(self):
        scores = classification_scores(Y_TRUE, Y_PRED)
        self.assertAlmostEqual(scores["accuracy"], 4 / 6)
        self.assertAlmostEqual(scores["spam_precision"], 1 / 2)
        self.assertAlmostEqual(scores["spam_recall"], 1 / 2)
        self.assertAlmostEqual(scores["spam_f1"], 1 / 2)
        self.assertAlmostEqual(scores["ham_f1"], 3 / 4)
        self.assertAlmostEqual(scores["macro_f1"], 5 / 8)


class EdgeCaseTests(unittest.TestCase):
    def test_no_spam_predicted_gives_zero_precision(self):
        scores = classification_scores([1, 0, 0], [0, 0, 0])
        self.assertEqual(scores["spam_precision"], 0.0)
        self.assertEqual(scores["spam_f1"], 0.0)

    def test_perfect_prediction(self):
        scores = classification_scores([1, 0, 1, 0], [1, 0, 1, 0])
        self.assertEqual(scores, {"accuracy": 1.0, "spam_precision": 1.0, "spam_recall": 1.0,
                                  "spam_f1": 1.0, "ham_f1": 1.0, "macro_f1": 1.0})


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.y_true = (rng.random(60) < 0.3).astype(int)
        self.y_pred = np.where(rng.random(60) < 0.8, self.y_true, 1 - self.y_true)

    def test_each_sample_is_macro_f1_of_resampled_messages(self):
        scores = bootstrap_macro_f1(self.y_true, self.y_pred, n_boot=20, seed=5)
        for score, index in zip(scores, bootstrap_indices(60, 20, seed=5)):
            expected = classification_scores(self.y_true[index], self.y_pred[index])["macro_f1"]
            self.assertAlmostEqual(score, expected)

    def test_same_seed_gives_paired_samples(self):
        first = bootstrap_macro_f1(self.y_true, self.y_pred, n_boot=50)
        second = bootstrap_macro_f1(self.y_true, self.y_pred, n_boot=50)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(bootstrap_macro_f1(self.y_true, self.y_true, n_boot=50), 1.0)

    def test_samples_spread_around_full_data_score(self):
        scores = bootstrap_macro_f1(self.y_true, self.y_pred, n_boot=500)
        full = classification_scores(self.y_true, self.y_pred)["macro_f1"]
        self.assertEqual(scores.shape, (500,))
        self.assertLess(np.percentile(scores, 2.5), full)
        self.assertGreater(np.percentile(scores, 97.5), full)


if __name__ == "__main__":
    unittest.main()
