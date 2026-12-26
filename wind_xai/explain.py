"""Interventional Shapley values on a fixed training background."""
from math import comb
import numpy as np


def explain(model, train, test, widths):
    if hasattr(model, 'coef_'):
        center = train.mean(axis=0)
        base = model.intercept_[0] + center @ model.coef_[0]
        values = (test - center) * model.coef_[0]
        target = model.decision_function(test)
    else:
        assert sum(widths) == train.shape[1]
        indices = np.random.default_rng(42).choice(len(train), 16, replace=False)
        reference = train[indices]
        n = len(widths)
        scores = []
        for mask in range(1 << n):
            use_test = np.repeat((mask >> np.arange(n)) & 1, widths)
            mixed = np.where(use_test, test[:, None, :], reference[None, :, :])
            pred = model.predict_proba(mixed.reshape(-1, train.shape[1]))[:, 1]
            scores.append(pred.reshape(len(test), -1).mean(axis=1))
        values = np.zeros((len(test), n))
        for j in range(n):
            for mask in range(1 << n):
                if not mask & (1 << j):
                    weight = 1 / (n * comb(n - 1, mask.bit_count()))
                    values[:, j] += weight * (scores[mask | (1 << j)] - scores[mask])
        base = scores[0]
        target = model.predict_proba(test)[:, 1]
    np.testing.assert_allclose(base + values.sum(axis=1), target, atol=1e-10)
    return values, base
