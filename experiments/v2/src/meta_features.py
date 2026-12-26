"""Teacher agreement and candidate-set evidence for disjoint learned stacking.

Teacher probabilities must be produced out of sample for every fitting reference.
Context here is explicitly the gated candidate set, at both train and inference.
"""
import numpy as np

TEACHERS = ('rich_prior', 'rich_tree', 'reverse_tree', 'attention_272')
FEATURE_COUNT = 316


def make_features(x, probabilities, lengths):
    x = np.asarray(x, dtype=np.float32)
    p = np.asarray(probabilities, dtype=np.float32)
    lengths = np.asarray(lengths)
    if lengths.size == 0:
        lengths = lengths.astype(np.int64)
    if x.ndim != 2 or x.shape[1] != 272 or p.shape != (len(x), 4):
        raise ValueError('Expected aligned N x272 features and N x4 teacher probabilities')
    if not np.isfinite(x).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid feature/probability values')
    if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer) or (lengths < 0).any() or lengths.sum() != len(x):
        raise ValueError('Invalid gated group lengths')
    out = np.zeros((len(x), FEATURE_COUNT), dtype=np.float32)
    out[:, :272] = x
    out[:, 272:276] = p
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    out[:, 276:280] = np.log(clipped / (1 - clipped))
    if not len(x):
        return out
    out[:, 280:284] = np.column_stack([p.min(1), p.max(1), p.mean(1), p.std(1)])
    column = 284
    for i in range(4):
        for j in range(i + 1, 4):
            out[:, column] = p[:, i] - p[:, j]
            column += 1
    offset = 0
    for length in lengths:
        stop = offset + length
        if length:
            current = p[offset:stop]
            ordered = np.sort(current, axis=0)
            best = ordered[-1]
            runner = ordered[-2] if length > 1 else np.zeros(4, np.float32)
            out[offset:stop, 290:294] = best
            out[offset:stop, 294:298] = runner
            out[offset:stop, 298:302] = current - best
            out[offset:stop, 302:306] = current - runner
            for j in range(4):
                out[offset:stop, 306+j] = np.searchsorted(ordered[:, j], current[:, j], side='right') / length
            out[offset:stop, 310] = length
        offset = stop
    for j, threshold in enumerate([.1, .5, .75, .9, .99]):
        out[:, 311+j] = (p >= threshold).sum(1)
    return out
