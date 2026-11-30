import warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from dimensionality_reduction import MyCSP


# Covariance estimation
def covariance(E, shrinkage=0.0):
    """Covariance between the rows of E (channels x times), divided by (n_times - 1).

    shrinkage in [0, 1]: C -> (1 - a) C + a * trace(C) / n_channels * I
    This pulls the matrix toward a scaled identity, which makes it better conditioned
    when there are few time points compared with the number of channels.
    """
    E = np.asarray(E, dtype=float)
    n_ch, n_t = E.shape
    Ec = E - E.mean(axis=1, keepdims=True)
    C = Ec @ Ec.T / (n_t - 1)
    if shrinkage:
        C = (1 - shrinkage) * C + shrinkage * np.trace(C) / n_ch * np.eye(n_ch)
    return C


def ledoit_wolf_shrinkage(X):
    """Shrinkage intensity of Ledoit & Wolf (2004), toward a scaled identity.

    X: (n_observations, n_features). Returns a number in [0, 1].
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    s_norm2 = np.sum(S ** 2)
    m = np.trace(S) / p
    d2 = (s_norm2 - p * m ** 2) / p
    b2 = (np.sum(np.sum(Xc ** 2, axis=1) ** 2) - n * s_norm2) / (n ** 2 * p)
    b2 = min(b2, d2)
    return 0.0 if d2 == 0 else b2 / d2


def shrunk_covariance(X, shrinkage=None):
    """Covariance of the rows of X (observations x features), divided by n.

    shrinkage: None (no shrinkage), a number in [0, 1], or "auto" (Ledoit-Wolf).
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    n, p = Xc.shape
    S = Xc.T @ Xc / n
    if shrinkage is None or (not isinstance(shrinkage, str) and shrinkage == 0):
        return S
    if isinstance(shrinkage, str):
        if shrinkage != "auto":
            raise ValueError("shrinkage must be None, a number in [0, 1] or 'auto'")
        scale = np.sqrt(np.diag(S))
        scale[scale == 0] = 1.0
        Z = Xc / scale
        alpha = ledoit_wolf_shrinkage(Z)
        R = Z.T @ Z / n
        R = (1 - alpha) * R + alpha * np.trace(R) / p * np.eye(p)
        return scale[:, None] * R * scale[None, :]
    return (1 - shrinkage) * S + shrinkage * np.trace(S) / p * np.eye(p)


# CSP with our own covariance
class CovCSP(MyCSP):
    """MyCSP, but the trial covariances come from our own `covariance` function."""
    def __init__(self, n_components=4, log=True, norm_trace=True, shrinkage=0.0):
        super().__init__(n_components=n_components, log=log, norm_trace=norm_trace)
        self.shrinkage = shrinkage

    def _mean_covariance(self, X_cls):
        covs = []
        for epoch in X_cls:
            c = covariance(epoch, self.shrinkage)
            if self.norm_trace:
                c = c / np.trace(c)
            covs.append(c)
        return np.mean(covs, axis=0)


# Our own LDA classifier (two classes)
class MyLDA(ClassifierMixin, BaseEstimator):
    """Linear Discriminant Analysis for two classes.

    Both classes share one covariance matrix S (average of the class covariances,
    weighted by the class frequencies). With the class means m0, m1:
        w = S^-1 (m1 - m0)        b = -1/2 w.(m0 + m1) + log(p1 / p0)
    A trial x is assigned to class 1 when  w.x + b > 0.
    """

    def __init__(self, shrinkage=None):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("MyLDA needs exactly two classes")
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        S = sum(p * shrunk_covariance(X[y == c], self.shrinkage)
                for p, c in zip(self.priors_, self.classes_))
        self.coef_ = np.linalg.lstsq(S, self.means_[1] - self.means_[0], rcond=None)[0]
        self.intercept_ = (-0.5 * self.coef_ @ (self.means_[0] + self.means_[1])
                           + np.log(self.priors_[1] / self.priors_[0]))
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def predict_proba(self, X):
        p1 = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p1, p1])
