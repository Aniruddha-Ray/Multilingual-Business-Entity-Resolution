"""Unlabeled partner-to-partner support from a frozen first-stage model."""
import re
import numpy as np
from rapidfuzz import fuzz
from rich_matcher import sims, digits
from matcher import overlaps
from common import norm


def support(a, b):
    result = []
    for left, right in [(a['name'], b['name']), (a['address'], b['address']),
                        (norm(a['raw_name']), norm(b['raw_name'])),
                        (digits(norm(a['raw_address'])), digits(norm(b['raw_address'])))]:
        result.extend(sims(left, right))
    return result


def anchor_features(candidates, probability, threshold=.95, max_anchors=2):
    """A candidate cannot provide evidence for itself. Selection ignores labels."""
    p = np.asarray(probability)
    eligible = np.flatnonzero(p >= threshold)
    eligible = eligible[np.argsort(-p[eligible], kind='stable')[:max_anchors]]
    result = np.zeros((len(candidates), 28), dtype=np.float32)
    result[:, 0] = p
    for i, candidate in enumerate(candidates):
        others = [j for j in eligible if j != i]
        result[i, 1] = len(others)
        if others:
            evidence = np.asarray([support(candidate, candidates[j]) for j in others])
            result[i, 2:26] = evidence.max(axis=0)
            result[i, 26] = max(p[j] for j in others)
            result[i, 27] = max((v[0] * v[6]) for v in evidence)
    return result
