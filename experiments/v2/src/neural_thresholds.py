"""Exact vectorized threshold curves for per-reference macro F0.5.

Binning once replaces repeated full-pair scans. Memory is O(references * thresholds).
The selected set agrees with NumPy's probability >= Python-float comparison,
including threshold ties after conversion to the probability dtype.
"""
import numpy as np


def macro_curve(y, probability, group, truth_counts, thresholds):
    p = np.asarray(probability)
    thresholds = np.asarray(thresholds)
    truth = np.asarray(truth_counts)
    if p.ndim != 1 or len(p) != len(y) or len(p) != len(group):
        raise ValueError('Mismatched pair arrays')
    if thresholds.ndim != 1 or not np.all(np.diff(thresholds) > 0):
        raise ValueError('Thresholds must be strictly increasing')
    if not len(thresholds):
        return np.empty(0, dtype=float)
    levels = len(thresholds) + 1
    effective = thresholds.astype(p.dtype)
    bucket = np.searchsorted(effective, p, side='right')
    index = np.asarray(group, dtype=np.int64) * levels + bucket
    predicted = np.bincount(index, minlength=len(truth) * levels).reshape(len(truth), levels)
    positive = np.bincount(index, weights=y, minlength=len(truth) * levels).reshape(len(truth), levels)
    predicted = np.cumsum(predicted[:, ::-1], axis=1)[:, ::-1][:, 1:]
    positive = np.cumsum(positive[:, ::-1], axis=1)[:, ::-1][:, 1:]
    denominator = .25 * truth[:, None] + predicted
    f = np.divide(1.25 * positive, denominator, out=np.zeros_like(positive), where=denominator > 0)
    f[(truth[:, None] == 0) & (predicted == 0)] = 1.
    return f.mean(axis=0)
