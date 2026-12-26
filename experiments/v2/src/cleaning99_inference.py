"""Portable frozen rescue scorer; ownership must be applied after core/graph.

At threshold0.95 retain only partners unclaimed by the completed core+graph/cross
ownership step. Among rescue claims, retain each partner's highest probability.
Never merge rescue into the original ownership contest, because that differs
from the evaluated conservative decoder.
"""
import numpy as np
from cleaning99_retrieval import rescue_candidates
from graph_cross_features import extend
from graph_cross_fast_inference import fast_support


class Cleaning99Inference:
    threshold = .95

    def __init__(self, retriever, stage1_model, cross_model):
        self.retriever = retriever
        self.stage1 = stage1_model
        self.cross = cross_model

    def score(self, record, original_candidates, original_features,
              stage1_probability, existing_pool_ids):
        originals = [(item, [0., 0., 0., 0.]) if isinstance(item, dict) else item
                     for item in original_candidates]
        base = np.asarray(original_features, dtype=np.float32).reshape(-1, 192)
        probability = np.asarray(stage1_probability, dtype=np.float32)
        if base.shape != (len(originals), 192) or probability.shape != (len(originals),):
            raise ValueError('Expected aligned original candidates,192features,stage1probabilities')
        existing = set(existing_pool_ids)
        if not {c['entity_id'] for c, _ in originals} <= existing:
            raise ValueError('Existing candidate pool must include all originals')
        rescued = {}
        for candidates in rescue_candidates(self.retriever, record).values():
            for candidate, rank in candidates:
                key = candidate['entity_id']
                if key not in existing and (key not in rescued or rank > rescued[key][1]):
                    rescued[key] = (candidate, rank)
        if not rescued:
            return []
        features = np.zeros((len(base), 226), dtype=np.float32)
        features[:, :192] = base
        features[:, 192] = probability
        union, ids = extend(self.retriever, self.stage1, record, originals, features,
                            [c['entity_id'] for c, _ in originals],
                            cross_results=list(rescued.values()), support_fn=fast_support)
        scores = self.cross.predict_proba(union[len(base):])[:, 1]
        return [{'candidate': rescued[key][0], 'rescue_probability': float(p)}
                for key, p in zip(ids[len(base):], scores)]
