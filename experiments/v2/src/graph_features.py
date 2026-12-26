"""Two-hop retrieval through frozen, label-free high-confidence partner anchors."""
import numpy as np
from anchor_features import support
from fast_rich_matcher import FastRichRetriever

CONTEXT_INDICES = [0, 1, 2, 8, 9, 10, 16, 20, 62, 68, 80, 98, 111, 112, 114, 117, 124]


def expand(retriever, model, record, candidates, base, cap=10):
    base = np.asarray(base, dtype=np.float32)
    if not len(candidates):
        return candidates, np.empty((0, 226), dtype=np.float32)
    probability = model.predict_proba(base)[:, 1]
    seeds = np.flatnonzero(probability >= .95)
    seeds = seeds[np.argsort(-probability[seeds], kind='stable')[:2]]
    original_ids = {c['entity_id'] for c, _ in candidates}
    novel = {}
    for seed_index in seeds:
        seed = candidates[seed_index][0]
        ranked = []
        for candidate, ranks in retriever.retrieve(seed):
            if candidate['entity_id'] in original_ids:
                continue
            similarity = support(seed, candidate)
            ranked.append((similarity[0] * similarity[6], candidate['entity_id'], candidate, ranks))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        for similarity, entity_id, candidate, ranks in ranked[:cap]:
            if entity_id not in novel:
                novel[entity_id] = [candidate, np.zeros(4, dtype=np.float32), 0, 0.]
            novel[entity_id][1] = np.maximum(novel[entity_id][1], ranks)
            novel[entity_id][2] += 1
            novel[entity_id][3] = max(novel[entity_id][3], similarity)
    expanded = list(candidates)
    graph = np.zeros((len(candidates) + len(novel), 6), dtype=np.float32)
    extra = []
    selected = base[:, CONTEXT_INDICES]
    best = selected.max(axis=0)
    runner = np.sort(selected, axis=0)[-2] if len(selected) > 1 else np.zeros(len(CONTEXT_INDICES))
    for entity_id in sorted(novel):
        candidate, ranks, count, similarity = novel[entity_id]
        pair = np.asarray(retriever.pair_features(record, candidate, [0., 0., 0., 0.]), dtype=np.float32)
        context = np.concatenate([best, pair[CONTEXT_INDICES] - best, pair[CONTEXT_INDICES] - runner])
        extra.append(np.concatenate([pair, context]))
        graph[len(expanded)] = [1, count, similarity, *ranks[:3]]
        expanded.append((candidate, [0., 0., 0., 0.]))
    if extra:
        extra = np.asarray(extra, dtype=np.float32)
        base = np.concatenate([base, extra])
        probability = np.concatenate([probability, model.predict_proba(extra)[:, 1]])
    anchors = np.zeros((len(expanded), 28), dtype=np.float32)
    anchors[:, 0] = probability
    # Only the ORIGINAL frozen-stage seeds are eligible, never a novel candidate.
    for i, (candidate, _) in enumerate(expanded):
        others = [j for j in seeds if j != i]
        anchors[i, 1] = len(others)
        if others:
            evidence = np.asarray([support(candidate, candidates[j][0]) for j in others])
            anchors[i, 2:26] = evidence.max(axis=0)
            anchors[i, 26] = max(probability[j] for j in others)
            anchors[i, 27] = max(v[0] * v[6] for v in evidence)
    return expanded, np.concatenate([base, anchors, graph], axis=1)
