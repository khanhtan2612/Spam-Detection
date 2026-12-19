import unittest

import numpy as np

from src.tfidf import TfidfVectorizer, tokenize

TRAIN = ["free prize call now", "free cash prize", "call me later", "meet me later", "free call"]
VALIDATION = ["validationonly free", "validationonly prize"]
SMALL = ["free free prize", "free call", "call me"]


def unit(row):
    row = np.asarray(row, dtype=float)
    return row / np.linalg.norm(row)


class TokenizeTests(unittest.TestCase):
    def test_keeps_words_with_at_least_two_characters(self):
        self.assertEqual(tokenize("I'm OK, u 2 WIN!! 100%"), ["ok", "win", "100"])


class TfidfTests(unittest.TestCase):
    def test_matches_formula_by_hand(self):
        vec = TfidfVectorizer(max_features=10, min_df=1).fit(["free free prize", "free call"])
        self.assertEqual(vec.feature_names(), ["call", "free", "prize"])
        idf = np.array([np.log(3 / 2) + 1, 1.0, np.log(3 / 2) + 1])
        np.testing.assert_allclose(vec.idf_, idf)
        row = np.array([0.0, (1 + np.log(2)) * idf[1], 1.0 * idf[2]])
        np.testing.assert_allclose(vec.transform(["free free prize"])[0], row / np.linalg.norm(row))

    def test_min_df_and_max_features(self):
        vec = TfidfVectorizer(max_features=3, min_df=2).fit(TRAIN)
        self.assertEqual(vec.feature_names(), ["call", "free", "later"])

    def test_rows_have_unit_norm_or_are_zero(self):
        vec = TfidfVectorizer(min_df=1).fit(TRAIN)
        X = vec.transform(TRAIN + ["hoàn toàn mới"])
        np.testing.assert_allclose(np.linalg.norm(X[:-1], axis=1), 1.0)
        np.testing.assert_array_equal(X[-1], 0.0)

    def test_validation_words_never_enter_vocabulary(self):
        vec = TfidfVectorizer(min_df=2).fit(TRAIN)
        vocabulary, idf = dict(vec.vocabulary_), vec.idf_.copy()
        X_val = vec.transform(VALIDATION)
        self.assertNotIn("validationonly", vec.vocabulary_)
        self.assertEqual(vec.vocabulary_, vocabulary)
        np.testing.assert_array_equal(vec.idf_, idf)
        self.assertEqual(X_val.shape, (2, len(vocabulary)))


class TfVariantTests(unittest.TestCase):
    def row(self, tf):
        vec = TfidfVectorizer(max_features=10, min_df=1, tf=tf, idf="none").fit(SMALL)
        self.assertEqual(vec.feature_names(), ["call", "free", "me", "prize"])
        return vec.transform(["free free prize"])[0]

    def test_each_tf_formula(self):
        expected = {
            "log": [0, 1 + np.log(2), 0, 1],
            "raw": [0, 2, 0, 1],
            "binary": [0, 1, 0, 1],
            "length": [0, 2 / 3, 0, 1 / 3],
            "augmented": [0, 0.5 + 0.5 * 2 / 2, 0, 0.5 + 0.5 * 1 / 2],
        }
        for tf, row in expected.items():
            with self.subTest(tf=tf):
                np.testing.assert_allclose(self.row(tf), unit(row))

    def test_length_tf_equals_raw_tf_after_l2_norm(self):
        np.testing.assert_allclose(self.row("length"), self.row("raw"))

    def test_augmented_uses_most_frequent_word_of_whole_message(self):
        vec = TfidfVectorizer(max_features=10, min_df=1, tf="augmented", idf="none").fit(SMALL)
        row = vec.transform(["free prize unknown unknown unknown"])[0]
        np.testing.assert_allclose(row, unit([0, 0.5 + 0.5 / 3, 0, 0.5 + 0.5 / 3]))


class IdfVariantTests(unittest.TestCase):
    def test_each_idf_formula(self):
        n, df = 3, np.array([2.0, 2.0, 1.0, 1.0])
        expected = {
            "smooth": np.log((1 + n) / (1 + df)) + 1,
            "plain": np.log(n / df),
            "prob": np.log((n - df) / df),
            "none": np.ones(4),
        }
        for idf, values in expected.items():
            with self.subTest(idf=idf):
                vec = TfidfVectorizer(max_features=10, min_df=1, idf=idf).fit(SMALL)
                np.testing.assert_allclose(vec.idf_, values)

    def test_prob_idf_is_negative_for_words_in_more_than_half_of_messages(self):
        vec = TfidfVectorizer(max_features=10, min_df=1, idf="prob").fit(SMALL)
        self.assertLess(vec.idf_[vec.vocabulary_["free"]], 0)
        self.assertGreater(vec.idf_[vec.vocabulary_["prize"]], 0)

    def test_default_is_log_tf_and_smooth_idf(self):
        default = TfidfVectorizer(min_df=1).fit(TRAIN)
        explicit = TfidfVectorizer(min_df=1, tf="log", idf="smooth").fit(TRAIN)
        np.testing.assert_array_equal(default.transform(TRAIN), explicit.transform(TRAIN))


if __name__ == "__main__":
    unittest.main()
