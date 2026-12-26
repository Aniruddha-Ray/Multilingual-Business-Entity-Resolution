"""Stable grouped inference for trained candidate-set neural matchers.

Example: predictor = load(bundle_path, device='cpu')
         probabilities = predictor.predict_grouped(X, lengths)
X is the original, unnormalized 192-feature matrix. Each length defines one
complete reference candidate set; probabilities preserve its exact flat order.
"""
import json
from pathlib import Path
import numpy as np
import torch
from train_set_network import SetMatcher
from train_neural_variants import AttentiveSetMatcher


class NeuralPredictor:
    def __init__(self, bundle_path, device='cpu', batch_size=64, threads=1):
        bundle = Path(bundle_path)
        report = json.loads((bundle / 'report.json').read_text())
        config = report['config']
        architecture = config.get('architecture', 'meanmax')
        if architecture not in {'meanmax', 'attention'}:
            raise ValueError(f'Unsupported neural architecture: {architecture}')
        self.device = torch.device(device)
        if self.device.type == 'cpu':
            torch.set_num_threads(threads)
        cls = AttentiveSetMatcher if architecture == 'attention' else SetMatcher
        self.model = cls(width=config['width']).to(self.device)
        self.model.load_state_dict(torch.load(bundle / 'model.pt', map_location=self.device, weights_only=True))
        self.model.eval()
        with np.load(bundle / 'normalization.npz') as z:
            self.mean, self.scale = z['mean'].copy(), z['scale'].copy()
        if self.mean.shape != (192,) or self.scale.shape != (192,) or not (self.scale > 0).all():
            raise ValueError('Invalid neural normalization')
        self.threshold = float(report['threshold'])
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError('batch_size must be positive')

    @classmethod
    def load(cls, bundle_path, device='cpu', **kwargs):
        return cls(bundle_path, device=device, **kwargs)

    def predict_grouped(self, X, lengths):
        X = np.asarray(X, dtype=np.float32)
        lengths = np.asarray(lengths)
        if lengths.size == 0:
            lengths = lengths.astype(np.int64)
        if X.ndim != 2 or X.shape[1] != 192 or not np.isfinite(X).all():
            raise ValueError('Expected a finite N x 192 feature matrix')
        if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer) or (lengths < 0).any() or int(lengths.sum()) != len(X):
            raise ValueError('Nonnegative integer group lengths must sum to the number of feature rows')
        if not len(X):
            return np.empty(0, dtype=np.float32)
        offsets = np.r_[0, np.cumsum(lengths)]
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(lengths), self.batch_size):
                stop = min(start + self.batch_size, len(lengths))
                current = lengths[start:stop]
                size = max(1, int(current.max(initial=0)))
                valid = np.arange(size)[None, :] < current[:, None]
                indices = offsets[start:stop, None] + np.arange(size)[None, :]
                indices = np.where(valid, indices, 0)
                features = X[indices]
                features = np.clip((np.sign(features) * np.log1p(np.abs(features)) - self.mean) / self.scale, -10., 10.)
                features = torch.as_tensor(features, device=self.device)
                mask = torch.as_tensor(valid, device=self.device)
                probability = torch.sigmoid(self.model(features, mask))[mask]
                probabilities.append(probability.cpu().numpy())
        return np.concatenate(probabilities)


def load(bundle_path, device='cpu', **kwargs):
    return NeuralPredictor.load(bundle_path, device=device, **kwargs)
