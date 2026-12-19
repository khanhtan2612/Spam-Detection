import warnings

import numpy as np


def top_eigenvectors(A, k, tol=1e-8, max_iter=5000, seed=42):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((A.shape[0], k)))
    AQ = A @ Q
    eigenvalues = np.zeros(k)
    for iteration in range(1, max_iter + 1):
        Q, R = np.linalg.qr(AQ)
        Q *= np.where(np.diag(R) < 0, -1, 1)
        AQ = A @ Q
        new_eigenvalues = np.einsum("ij,ij->j", Q, AQ)
        change = np.max(np.abs(new_eigenvalues - eigenvalues))
        eigenvalues = new_eigenvalues
        if change < tol * eigenvalues.max():
            break
    else:
        warnings.warn(f"Orthogonal iteration chưa hội tụ sau {max_iter} vòng.")
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], Q[:, order], iteration


class TruncatedSVD:
    def __init__(self, k, tol=1e-8, seed=42):
        self.k = k
        self.tol = tol
        self.seed = seed

    def _prepare(self, X):
        return X

    def fit(self, X, y=None):
        A = self._prepare(X)
        eigenvalues, V, self.n_iter_ = top_eigenvectors(A.T @ A, self.k, self.tol, seed=self.seed)
        self.singular_values_ = np.sqrt(np.maximum(eigenvalues, 0))
        self.components_ = V.T
        self.total_energy_ = float(np.sum(A ** 2))
        return self

    def transform(self, X):
        return self._prepare(X) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_

    def loss(self):
        return self.total_energy_ - float(np.sum(self.singular_values_ ** 2))

    def score(self):
        return float(np.sum(self.singular_values_ ** 2)) / self.total_energy_


class PCA(TruncatedSVD):
    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        super().fit(X)
        self.explained_variance_ = self.singular_values_ ** 2 / (len(X) - 1)
        return self

    def _prepare(self, X):
        return X - self.mean_

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


def fisher_ratio(z, y):
    z, y = np.ravel(z), np.asarray(y)
    z_ham, z_spam = z[y == 0], z[y == 1]
    between = (z_spam.mean() - z_ham.mean()) ** 2
    within = (np.sum((z_ham - z_ham.mean()) ** 2) + np.sum((z_spam - z_spam.mean()) ** 2)) / len(z)
    return float(between / within)


class LDA:
    def __init__(self, shrinkage=1.0):
        self.shrinkage = shrinkage
        self.k = 1

    def fit(self, X, y):
        y = np.asarray(y)
        X_ham, X_spam = X[y == 0], X[y == 1]
        self.mean_ham_, self.mean_spam_ = X_ham.mean(axis=0), X_spam.mean(axis=0)
        centered_ham, centered_spam = X_ham - self.mean_ham_, X_spam - self.mean_spam_
        self.within_scatter_ = centered_ham.T @ centered_ham + centered_spam.T @ centered_spam
        difference = self.mean_spam_ - self.mean_ham_
        regularized = self.within_scatter_ + self.shrinkage * np.eye(X.shape[1])
        w = np.linalg.solve(regularized, difference)
        self.direction_ = w / np.sqrt(np.mean((X @ w) ** 2))
        self.fisher_ratio_ = fisher_ratio(X @ self.direction_, y)
        return self

    def transform(self, X):
        return (X @ self.direction_)[:, None]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def score(self):
        return self.fisher_ratio_
