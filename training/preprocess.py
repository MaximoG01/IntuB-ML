"""
Scaling of the predictors before the penalty (thyroid-lr-v2, SPEC §12).

v1 standardized every column (mean 0, SD 1). For a yes/no sign that is rare, 1 SD is a small step: the
L2 penalty then shrinks it little in real units, and "no -> yes" became a very large effect (history of
difficult intubation: 6 patients with "yes", OR 8.5). Here yes/no signs stay on their 0/1 scale and
continuous ones are divided by 2 SD (Gelman, Stat Med 2008), so that one unit means a comparable step
for every predictor and the penalty treats them alike.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ItemScaler(BaseEstimator, TransformerMixin):
    """Centre every column; divide continuous columns by 2 SD; leave the `binary` columns (indices) at 0/1."""

    def __init__(self, binary=()):
        self.binary = binary

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        is_binary = np.isin(np.arange(X.shape[1]), list(self.binary))
        self.scale_ = np.where(is_binary, 1.0, 2.0 * sd)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_
