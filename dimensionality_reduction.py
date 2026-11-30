import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin


class LogPower(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.log((X ** 2).mean(axis=2))


class MyCSP(BaseEstimator, TransformerMixin):

    def __init__(self, n_components=4, log=True, norm_trace=True):
        self.n_components = n_components
        self.log = log
        self.norm_trace = norm_trace

    def _mean_covariance(self, X_cls):
        """Average covariance (n_channels, n_channels) over the trials of one class."""
        covs = []
        for epoch in X_cls:
            c = np.cov(epoch)
            if self.norm_trace:
                c = c / np.trace(c) # normalize covariance matrix by by the sum of its diagonal elements (trace)
            covs.append(c)
        return np.mean(covs, axis=0)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("MyCSP needs exactly two classes")

        c1 = self._mean_covariance(X[y == classes[0]])
        c2 = self._mean_covariance(X[y == classes[1]])
        composite = c1 + c2

        # Generalized eigenproblem: c1 w = lambda (c1 + c2) w
        # eigenvalues come sorted ascending; the filters are the COLUMNS of eigvecs
        eigvals, eigvecs = eigh(c1, composite)

        # Both ends: smallest eigenvalues favor class 2, largest favor class 1
        n_low = self.n_components // 2
        n_high = self.n_components - n_low
        idx = np.r_[np.arange(n_low), np.arange(len(eigvals) - n_high, len(eigvals))]

        self.eigenvalues_ = eigvals[idx]
        self.filters_ = eigvecs[:, idx].T # (n_components, n_channels)
        return self

    def transform(self, X):
        X = np.asarray(X)
        # Z = W^T X for every trial: (n_trials, n_components, n_times)
        Z = np.einsum("kc,nct->nkt", self.filters_, X)
        power = Z.var(axis=2) # (n_trials, n_components)
        return np.log(power) if self.log else power