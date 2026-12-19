import numpy as np

from .metrics import classification_scores


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegressionGD:
    def __init__(self, lam=1.0, lr=2.0, epochs=20000, tol=1e-10):
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.tol = tol

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def loss(self, X, y):
        n = len(y)
        p = np.clip(self.predict_proba(X), 1e-12, 1 - 1e-12)
        cross_entropy = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return cross_entropy + self.lam / (2 * n) * np.sum(self.w ** 2)

    def gradient(self, X, y):
        n = len(y)
        error = self.predict_proba(X) - y
        grad_w = X.T @ error / n + self.lam / n * self.w
        grad_b = np.mean(error)
        return grad_w, grad_b

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        self.loss_history_ = [self.loss(X, y)]
        for _ in range(self.epochs):
            grad_w, grad_b = self.gradient(X, y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.loss_history_.append(self.loss(X, y))
            if abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.tol:
                break
        self.n_epochs_ = len(self.loss_history_) - 1
        return self

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        return classification_scores(y, self.predict(X))


def gradient_check(X, y, lam=1.0, eps=1e-6, seed=0):
    rng = np.random.default_rng(seed)
    model = LogisticRegressionGD(lam=lam)
    model.w, model.b = rng.normal(size=X.shape[1]), float(rng.normal())
    grad_w, grad_b = model.gradient(X, y)
    numeric = []
    for j in range(X.shape[1] + 1):
        values = []
        for step in (eps, -eps):
            shifted = LogisticRegressionGD(lam=lam)
            shifted.w, shifted.b = model.w.copy(), model.b
            if j < X.shape[1]:
                shifted.w[j] += step
            else:
                shifted.b += step
            values.append(shifted.loss(X, y))
        numeric.append((values[0] - values[1]) / (2 * eps))
    analytic = np.append(grad_w, grad_b)
    return float(np.max(np.abs(analytic - np.array(numeric))))
