"""Point 22 (research/ablation): target-side (S2/S3-only) graph evidence.

Research experiment only -- see `point22_eval_graph_evidence.py`. Nothing
here is imported by, or wired into, the production pipeline.

Builds a sparse neighbor graph among S2/S3 target records and derives, for
an existing S1 -> candidate pair, evidence about whether the candidate's
target-side neighborhood corroborates the match. S1 is never a graph node;
edges only ever connect two S2/S3 records.

Edge discovery reuses the SAME already-scalable production BM25 retriever,
self-querying the identical target index every S1 query already uses (a
target record standing in as its own query, excluding itself from the
hits). This is deliberate, not incidental: finding each of N targets' nearest
neighbors via a brute-force embedding-similarity search is O(N^2 / country
partition) -- on this experiment's own 1M-row haystack the largest country
partition alone (~600k rows) would need on the order of 3.6*10^11 dot
products, and it gets worse at the ~10M-row full corpus, not better.
Self-querying BM25 is O(N*k), the same cost the retriever already pays for
every S1 query, because it IS that mechanism. Edge *weight* still uses Phase
3 SVD cosine similarity (name + address), but only over the k candidates
BM25 already narrowed things down to -- never a dense pairwise matrix.

No ground truth is read anywhere in this file: `build_graph_edges` takes a
caller-supplied `weight_fn` (in practice, SVD cosine over observable
business_name/business_address text) and a caller-supplied neighbor
candidate list (in practice, BM25 self-query hits); neither can see match
labels.
"""
import numpy as np

MAX_NEIGHBORS = 8
STRONG_THRESHOLD = 0.75

GRAPH_FEATURE_NAMES = [
    'target_has_neighbors', 'target_neighbor_count', 'target_max_neighbor_similarity',
    'target_mean_topk_neighbor_similarity', 'target_num_strong_neighbors',
    's1_max_neighbor_similarity', 's1_mean_topk_neighbor_similarity',
    's1_num_strong_supported_neighbors', 's1_weighted_neighbor_support', 'graph_consistency',
]


def build_graph_edges(node_id, neighbor_ids, weight_fn, k=MAX_NEIGHBORS):
    """neighbor_ids: candidate neighbor entity_ids for node_id, already
    country-filtered by whatever produced them (the retriever already does
    this). Self-neighbors are dropped here regardless of whether the caller
    already excluded them, so this is never leaky by omission.

    weight_fn(a, b) -> float similarity; symmetric in practice (SVD cosine),
    but not required to be. Ties broken by input order (Python sort is
    stable), so results are deterministic for a fixed neighbor_ids order.

    Returns up to k (neighbor_id, weight) pairs, weight-descending.
    """
    edges = [(nid, weight_fn(node_id, nid)) for nid in neighbor_ids if nid != node_id]
    edges.sort(key=lambda e: -e[1])
    return edges[:k]


def target_neighborhood_features(edges):
    """Properties of the candidate's target-side neighborhood alone (no S1
    involved). Returns [target_has_neighbors, target_neighbor_count,
    target_max_neighbor_similarity, target_mean_topk_neighbor_similarity,
    target_num_strong_neighbors]."""
    if not edges:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    weights = np.array([w for _, w in edges], dtype=np.float64)
    return [1.0, float(len(edges)), float(weights.max()), float(weights.mean()),
            float((weights >= STRONG_THRESHOLD).sum())]


def s1_to_neighborhood_features(edges, s1_similarity_of, direct_s1_to_target_similarity):
    """The central hypothesis: does S1 also have strong evidence against this
    candidate's target-side neighbors, beyond the direct S1<->candidate
    comparison? `s1_similarity_of`: {neighbor_id: similarity(S1, neighbor)},
    computed by the caller from the same SVD space used for edge weights --
    never from ground truth. `direct_s1_to_target_similarity`: the same kind
    of similarity for S1 vs. the candidate itself, used only as the
    reference point for `graph_consistency`.

    Returns [s1_max_neighbor_similarity, s1_mean_topk_neighbor_similarity,
    s1_num_strong_supported_neighbors, s1_weighted_neighbor_support,
    graph_consistency].
    """
    if not edges:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    sims = np.array([s1_similarity_of.get(nid, 0.0) for nid, _ in edges], dtype=np.float64)
    weights = np.array([w for _, w in edges], dtype=np.float64)
    max_sim = float(sims.max())
    return [max_sim, float(sims.mean()), float((sims >= STRONG_THRESHOLD).sum()),
            float((weights * sims).sum() / len(edges)), max_sim - direct_s1_to_target_similarity]


def graph_features(edges, s1_similarity_of, direct_s1_to_target_similarity):
    """All 10 `GRAPH_FEATURE_NAMES` values, in order, for one S1->candidate pair."""
    return (target_neighborhood_features(edges)
            + s1_to_neighborhood_features(edges, s1_similarity_of, direct_s1_to_target_similarity))
