"""Portable candidate-set ensemble with optional novel retrieval branches."""
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from neural_predict import load as load_neural
from reverse_fast_evidence import FastReverseEvidence, anchor_features


def resolved_assets(manifest):
    path = Path(manifest).resolve()
    config = json.loads(path.read_text())
    result = {}
    for key in ['stage1_model', 'reverse_model', 'neural_bundle', 'tree_model', 'graph_model', 'cross_model', 'reverse_neural_bundle']:
        if key in config:
            value = Path(config[key])
            result[key] = value if value.is_absolute() else path.parent / value
    return config, result


def aligned_decision_score(probability, branch_threshold, common_threshold):
    """Align threshold-relative odds, not pretend branches share calibration.

    Scores are solely decision/rival-ranking values. They are not calibrated
    match probabilities. This monotone map preserves each branch's selection.
    """
    if not 0 < branch_threshold < 1 or not 0 < common_threshold < 1:
        raise ValueError('Branch and common thresholds must be strictly inside (0,1)')
    p = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid branch probabilities')
    c, t = common_threshold, branch_threshold
    denominator = c * (1 - t) * p + (1 - c) * t * (1 - p)
    score = np.clip(c + c * (1 - c) * (p - t) / denominator, 0, 1)
    # Preserve threshold inclusion despite floating point cancellation.
    score = np.where(p >= branch_threshold, np.maximum(score, common_threshold),
                     np.minimum(score, np.nextafter(common_threshold, -np.inf)))
    return score


def classifier(path):
    model = xgb.XGBClassifier(n_jobs=1)
    model.load_model(path)
    model.set_params(n_jobs=1, device='cpu')
    return model


class EnsemblePredictor:
    def __init__(self, manifest, references, retriever=None):
        self.config, assets = resolved_assets(manifest)
        self.weight = float(self.config['neural_weight'])
        self.tree_weight = float(self.config.get('tree_weight', 0))
        self.reverse_neural_weight = float(self.config.get('reverse_neural_weight', 0))
        self.reverse_weight = 1 - self.weight - self.tree_weight - self.reverse_neural_weight
        if min(self.weight, self.tree_weight, self.reverse_neural_weight, self.reverse_weight) < -1e-8:
            raise ValueError('Explicit model weights must be nonnegative and sum to at most one')
        self.stage1 = classifier(assets['stage1_model']) if 'stage1_model' in assets else None
        self.stage2 = classifier(assets['reverse_model']) if self.reverse_weight > 1e-8 else None
        self.tree = classifier(assets['tree_model']) if self.tree_weight else None
        self.neural = load_neural(assets['neural_bundle'], device='cpu', threads=1) if self.weight else None
        self.reverse_neural = None
        if self.reverse_neural_weight:
            from neural_reverse_predict import load as load_reverse_neural
            self.reverse_neural = load_reverse_neural(assets['reverse_neural_bundle'], device='cpu', threads=1)
        needs_reverse = self.stage2 is not None or self.reverse_neural is not None
        if needs_reverse and self.stage1 is None:
            raise ValueError('Reverse evidence needs a frozen stage1 model')
        self.reverse = FastReverseEvidence(references) if needs_reverse else None
        self.novel = None
        if 'graph_model' in assets or 'cross_model' in assets:
            from graph_cross_fast_inference import GraphCrossFastInference
            if self.stage1 is None or retriever is None:
                raise ValueError('Novel retrieval requires stage1 model and rich retriever')
            self.novel = GraphCrossFastInference(retriever, self.stage1,
                classifier(assets['graph_model']), classifier(assets['cross_model']))
            for key in ['threshold', 'graph_threshold', 'cross_threshold']:
                if not 0 < self.config[key] < 1:
                    raise ValueError('Missing/invalid novel branch threshold: ' + key)

    def _predict(self, records, candidates, matrix):
        matrix = np.asarray(matrix, dtype=np.float32)
        lengths = np.asarray([len(c) for c in candidates], dtype=np.int32)
        if len(records) != len(candidates) or lengths.sum() != len(matrix):
            raise ValueError('Group metadata does not match feature rows')
        if not len(matrix):
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        first = self.stage1.predict_proba(matrix)[:, 1] if self.stage1 is not None else None
        result = np.zeros(len(matrix), dtype=np.float32)
        if self.reverse is not None:
            offsets = np.r_[0, np.cumsum(lengths)]
            extra = np.empty((len(matrix), 80), dtype=np.float32)
            for i, (record, group) in enumerate(zip(records, candidates)):
                start, stop = offsets[i:i + 2]
                extra[start:stop, :28] = anchor_features([c for c, _ in group], first[start:stop])
                for j, (candidate, _) in zip(range(start, stop), group):
                    extra[j, 28:] = self.reverse.features(record, candidate, float(first[j]))
            full = np.concatenate([matrix, extra], axis=1)
            if self.stage2 is not None:
                result += self.reverse_weight * self.stage2.predict_proba(full)[:, 1]
            if self.reverse_neural is not None:
                result += self.reverse_neural_weight * self.reverse_neural.predict_grouped(full, lengths)
        if self.neural is not None:
            result += self.weight * self.neural.predict_grouped(matrix, lengths)
        if self.tree is not None:
            result += self.tree_weight * self.tree.predict_proba(matrix)[:, 1]
        return result, first

    def predict(self, records, candidates, matrix):
        return self._predict(records, candidates, matrix)[0]

    def predict_expanded(self, records, candidates, matrix):
        """Return group IDs/scores; original context is never altered by new hits."""
        core, first = self._predict(records, candidates, matrix)
        offsets = np.r_[0, np.cumsum([len(c) for c in candidates])]
        all_ids, all_scores = [], []
        for i, (record, group) in enumerate(zip(records, candidates)):
            start, stop = offsets[i:i + 2]
            ids = [c['entity_id'] for c, _ in group]
            scores = core[start:stop].astype(np.float64).tolist()
            if self.novel is not None:
                novel = self.novel.score(record, group, matrix[start:stop], first[start:stop])
                for item in novel:
                    branch = item['branch']
                    p = item['graph_probability'] if branch == 'graph' else item['cross_probability']
                    ids.append(item['candidate']['entity_id'])
                    scores.append(float(aligned_decision_score(p, self.config[branch + '_threshold'], self.config['threshold'])))
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate candidate after novel retrieval')
            all_ids.append(ids)
            all_scores.append(np.asarray(scores, dtype=np.float64))
        return all_ids, all_scores
