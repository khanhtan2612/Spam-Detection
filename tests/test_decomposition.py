import unittest

import numpy as np

from src.decomposition import LDA, PCA, TruncatedSVD, fisher_ratio, top_eigenvectors

try:
    import sklearn
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.decomposition import TruncatedSVD as SklearnSVD
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
except ImportError:
    sklearn = None

TOL = 1e-14
SIGMA_RTOL, PROJECTOR_ATOL = 1e-8, 1e-6


def sample_matrix(n=40, d=8, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)) * (5 * 0.6 ** np.arange(d)) + rng.uniform(0.5, 1.5, d)


def two_class_data(n=120, d=6, seed=1):
    rng = np.random.default_rng(seed)
    y = (np.arange(n) < n // 3).astype(int)
    mixing = rng.standard_normal((d, d))
    X = rng.standard_normal((n, d)) @ mixing + np.outer(y, rng.uniform(0.5, 1.5, d))
    return X, y


def projector(rows):
    return rows.T @ rows


def within_scatter_and_difference(X, y):
    within = np.zeros((X.shape[1], X.shape[1]))
    for label in (0, 1):
        centered = X[y == label] - X[y == label].mean(axis=0)
        within += centered.T @ centered
    return within, X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0)


class TopEigenvectorTests(unittest.TestCase):
    def test_matches_numpy_eigh(self):
        X = sample_matrix()
        A = X.T @ X
        values, vectors, _ = top_eigenvectors(A, 3, tol=TOL)
        expected_values, expected_vectors = np.linalg.eigh(A)
        np.testing.assert_allclose(values, expected_values[::-1][:3], rtol=SIGMA_RTOL)
        top = expected_vectors[:, ::-1][:, :3]
        np.testing.assert_allclose(vectors @ vectors.T, top @ top.T, atol=PROJECTOR_ATOL)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12)

    def test_warns_when_not_converged_and_values_match_vectors(self):
        X = sample_matrix()
        A = X.T @ X
        with self.assertWarns(UserWarning):
            values, vectors, n_iter = top_eigenvectors(A, 3, max_iter=2)
        self.assertEqual(n_iter, 2)
        np.testing.assert_allclose(values, np.einsum("ij,ij->j", vectors, A @ vectors))


class TruncatedSVDTests(unittest.TestCase):
    def setUp(self):
        self.X = sample_matrix()
        _, self.sigma, self.Vt = np.linalg.svd(self.X, full_matrices=False)

    def test_singular_values_and_subspace_match_numpy(self):
        for k in (1, 3, 5):
            with self.subTest(k=k):
                svd = TruncatedSVD(k, tol=TOL).fit(self.X)
                np.testing.assert_allclose(svd.singular_values_, self.sigma[:k], rtol=SIGMA_RTOL)
                np.testing.assert_allclose(projector(svd.components_), projector(self.Vt[:k]),
                                           atol=PROJECTOR_ATOL)

    def test_loss_is_tail_energy_and_score_is_kept_energy(self):
        svd = TruncatedSVD(3, tol=TOL).fit(self.X)
        X_k = svd.inverse_transform(svd.transform(self.X))
        tail = np.sum(self.sigma[3:] ** 2)
        self.assertAlmostEqual(svd.loss(), tail, places=8)
        self.assertAlmostEqual(np.sum((self.X - X_k) ** 2), tail, places=8)
        self.assertAlmostEqual(svd.score(), 1 - tail / np.sum(self.sigma ** 2), places=10)

    def test_loss_decreases_with_k_and_vanishes_at_full_rank(self):
        losses = [TruncatedSVD(k, tol=TOL).fit(self.X).loss() for k in range(1, 9)]
        self.assertTrue(all(a > b for a, b in zip(losses, losses[1:])))
        self.assertLess(abs(losses[-1]), 1e-8)

    def test_first_columns_of_large_k_match_separate_fit(self):
        large = TruncatedSVD(6, tol=TOL).fit(self.X)
        for k in (1, 3, 5):
            with self.subTest(k=k):
                alone = TruncatedSVD(k, tol=TOL).fit(self.X)
                np.testing.assert_allclose(large.singular_values_[:k], alone.singular_values_,
                                           rtol=SIGMA_RTOL)
                np.testing.assert_allclose(projector(large.components_[:k]),
                                           projector(alone.components_), atol=PROJECTOR_ATOL)


class PCATests(unittest.TestCase):
    def setUp(self):
        self.X = sample_matrix()

    def test_matches_eigh_of_covariance(self):
        pca = PCA(3, tol=TOL).fit(self.X)
        Xc = self.X - self.X.mean(axis=0)
        values, vectors = np.linalg.eigh(Xc.T @ Xc / (len(self.X) - 1))
        np.testing.assert_allclose(pca.explained_variance_, values[::-1][:3], rtol=SIGMA_RTOL)
        top = vectors[:, ::-1][:, :3]
        np.testing.assert_allclose(projector(pca.components_), top @ top.T, atol=PROJECTOR_ATOL)

    def test_pca_equals_svd_of_centered_data(self):
        pca = PCA(3, tol=TOL).fit(self.X)
        Xc = self.X - self.X.mean(axis=0)
        _, sigma, Vt = np.linalg.svd(Xc, full_matrices=False)
        np.testing.assert_allclose(pca.singular_values_, sigma[:3], rtol=SIGMA_RTOL)
        self.assertAlmostEqual(pca.score(), np.sum(sigma[:3] ** 2) / np.sum(sigma ** 2), places=10)

    def test_new_data_uses_training_mean(self):
        pca = PCA(3, tol=TOL).fit(self.X)
        mean = pca.mean_.copy()
        new = self.X[:2] + 100.0
        Z = pca.transform(new)
        np.testing.assert_allclose(Z, (new - self.X.mean(axis=0)) @ pca.components_.T)
        np.testing.assert_array_equal(pca.mean_, mean)
        full = PCA(8, tol=TOL).fit(self.X)
        np.testing.assert_allclose(full.inverse_transform(full.transform(new)), new, atol=1e-8)


class LDATests(unittest.TestCase):
    def setUp(self):
        self.X, self.y = two_class_data()
        self.within, self.difference = within_scatter_and_difference(self.X, self.y)

    def test_direction_matches_closed_form(self):
        for shrinkage in (0.0, 1.0, 50.0):
            with self.subTest(shrinkage=shrinkage):
                lda = LDA(shrinkage).fit(self.X, self.y)
                expected = np.linalg.solve(self.within + shrinkage * np.eye(6), self.difference)
                cos = lda.direction_ @ expected / np.linalg.norm(lda.direction_) / np.linalg.norm(expected)
                self.assertAlmostEqual(cos, 1.0, places=10)
                np.testing.assert_allclose(lda.within_scatter_, self.within)

    def test_fisher_ratio_is_largest_without_shrinkage(self):
        lda = LDA(0.0).fit(self.X, self.y)
        best = len(self.X) * self.difference @ np.linalg.solve(self.within, self.difference)
        self.assertAlmostEqual(lda.score(), best, places=8)
        rng = np.random.default_rng(7)
        for w in rng.standard_normal((200, 6)):
            self.assertLess(fisher_ratio(self.X @ w, self.y), lda.score())

    def test_fisher_ratio_with_shrinkage_beats_random_directions(self):
        lda = LDA(10.0).fit(self.X, self.y)
        random_ratios = [fisher_ratio(self.X @ w, self.y)
                         for w in np.random.default_rng(8).standard_normal((200, 6))]
        self.assertGreater(lda.score(), np.median(random_ratios))
        self.assertLessEqual(lda.score(), LDA(0.0).fit(self.X, self.y).score())

    def test_two_classes_give_one_dimension(self):
        between = np.outer(self.difference, self.difference)
        self.assertEqual(np.linalg.matrix_rank(between), 1)
        eigenvalues = np.linalg.eigvals(np.linalg.solve(self.within, between))
        self.assertEqual(int(np.sum(np.abs(eigenvalues) > 1e-9 * np.abs(eigenvalues).max())), 1)
        Z = LDA(1.0).fit_transform(self.X, self.y)
        self.assertEqual(Z.shape, (len(self.X), 1))

    def test_projection_has_unit_rms_and_spam_on_positive_side(self):
        lda = LDA(1.0).fit(self.X, self.y)
        z = lda.transform(self.X).ravel()
        self.assertAlmostEqual(np.mean(z ** 2), 1.0)
        self.assertGreater(z[self.y == 1].mean(), z[self.y == 0].mean())


@unittest.skipIf(sklearn is None, "chưa cài scikit-learn")
class SklearnComparisonTests(unittest.TestCase):
    def setUp(self):
        self.X = sample_matrix()

    def test_svd_matches_sklearn_arpack(self):
        custom = TruncatedSVD(3, tol=TOL).fit(self.X)
        reference = SklearnSVD(3, algorithm="arpack").fit(self.X)
        np.testing.assert_allclose(custom.singular_values_, reference.singular_values_, rtol=SIGMA_RTOL)
        np.testing.assert_allclose(projector(custom.components_), projector(reference.components_),
                                   atol=PROJECTOR_ATOL)

    def test_pca_matches_sklearn_full(self):
        custom = PCA(3, tol=TOL).fit(self.X)
        reference = SklearnPCA(3, svd_solver="full").fit(self.X)
        np.testing.assert_allclose(custom.explained_variance_, reference.explained_variance_, rtol=SIGMA_RTOL)
        np.testing.assert_allclose(custom.mean_, reference.mean_)
        np.testing.assert_allclose(projector(custom.components_), projector(reference.components_),
                                   atol=PROJECTOR_ATOL)

    def test_lda_matches_sklearn_with_same_shrinkage(self):
        X, y = two_class_data()
        shrinkage = 5.0
        within, _ = within_scatter_and_difference(X, y)
        alpha = shrinkage / (shrinkage + np.trace(within) / X.shape[1])
        reference = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=alpha).fit(X, y)
        custom = LDA(shrinkage).fit(X, y)
        w = reference.coef_.ravel()
        cos = custom.direction_ @ w / np.linalg.norm(custom.direction_) / np.linalg.norm(w)
        self.assertAlmostEqual(cos, 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
