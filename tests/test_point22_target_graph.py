"""Target-graph checks: edge construction, no self-neighbor leakage, no GT
usage, deterministic construction, missing-address handling, feature shapes.
"""
import inspect

import pytest

from point22_target_graph import (
    GRAPH_FEATURE_NAMES, build_graph_edges, graph_features, s1_to_neighborhood_features,
    target_neighborhood_features,
)


def const_weight(weights):
    """weight_fn stub: weights[(a, b)] or weights[(b, a)], else 0.0 (models
    a missing-address pair with no usable similarity)."""
    def fn(a, b):
        return weights.get((a, b), weights.get((b, a), 0.0))
    return fn


def test_no_self_neighbor_leakage_even_if_caller_forgot_to_exclude_it():
    edges = build_graph_edges('t1', ['t1', 't2', 't3'], const_weight({('t1', 't2'): 0.9, ('t1', 't3'): 0.5}))
    assert all(nid != 't1' for nid, _ in edges)
    assert edges == [('t2', 0.9), ('t3', 0.5)]


def test_top_k_neighbor_selection_is_weight_descending_and_capped():
    weights = {('t1', f't{i}'): 1.0 / i for i in range(2, 20)}
    edges = build_graph_edges('t1', [f't{i}' for i in range(2, 20)], const_weight(weights), k=3)
    assert len(edges) == 3
    assert [w for _, w in edges] == sorted([w for _, w in edges], reverse=True)
    assert edges[0][0] == 't2'  # weight 1/2, the largest


def test_deterministic_construction_for_fixed_inputs():
    weights = {('t1', 't2'): 0.9, ('t1', 't3'): 0.9, ('t1', 't4'): 0.3}
    a = build_graph_edges('t1', ['t2', 't3', 't4'], const_weight(weights))
    b = build_graph_edges('t1', ['t2', 't3', 't4'], const_weight(weights))
    assert a == b  # same order for tied weights too (stable sort)


def test_missing_address_pair_falls_back_to_zero_weight_not_a_crash():
    # weight_fn models "no address on either side -> similarity 0" by simply
    # having no entry for that pair; build_graph_edges must not special-case it.
    edges = build_graph_edges('t1', ['t2'], const_weight({}))
    assert edges == [('t2', 0.0)]


def test_isolated_node_gets_zero_valued_features_not_missing_or_crash():
    assert target_neighborhood_features([]) == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert s1_to_neighborhood_features([], {}, 0.3) == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert graph_features([], {}, 0.3) == [0.0] * len(GRAPH_FEATURE_NAMES) == [0.0] * 10


def test_target_neighborhood_features_shape_and_values():
    edges = [('t2', 0.9), ('t3', 0.6), ('t4', 0.2)]
    has, count, mx, mean, strong = target_neighborhood_features(edges)
    assert has == 1.0 and count == 3.0 and mx == 0.9
    assert mean == pytest.approx((0.9 + 0.6 + 0.2) / 3)
    assert strong == 1.0  # only 0.9 clears the 0.75 threshold


def test_s1_to_neighborhood_support_reflects_indirect_evidence():
    edges = [('t2', 0.9), ('t3', 0.6)]
    s1_sim = {'t2': 0.95, 't3': 0.1}
    max_sim, mean_sim, strong, weighted, consistency = s1_to_neighborhood_features(edges, s1_sim, 0.2)
    assert max_sim == 0.95
    assert mean_sim == pytest.approx((0.95 + 0.1) / 2)
    assert strong == 1.0
    assert weighted == pytest.approx((0.9 * 0.95 + 0.6 * 0.1) / 2)
    assert consistency == pytest.approx(0.95 - 0.2)  # indirect support far exceeds weak direct evidence


def test_s1_to_neighborhood_defaults_unknown_neighbor_similarity_to_zero():
    # a neighbor missing from s1_similarity_of must not crash or be skipped silently
    max_sim, mean_sim, *_ = s1_to_neighborhood_features([('t2', 0.9)], {}, 0.0)
    assert max_sim == 0.0 and mean_sim == 0.0


def test_graph_features_length_matches_declared_names():
    edges = [('t2', 0.9), ('t3', 0.6)]
    values = graph_features(edges, {'t2': 0.8, 't3': 0.1}, 0.3)
    assert len(values) == len(GRAPH_FEATURE_NAMES) == len(set(GRAPH_FEATURE_NAMES))


def test_no_function_here_accepts_a_ground_truth_or_label_argument():
    # static guard: none of this module's public functions take anything
    # named like a truth/label input, so ground truth cannot leak into the graph.
    import point22_target_graph as m
    suspicious = {'truth', 'label', 'labels', 'y', 'ground_truth', 'gt', 'match', 'matches'}
    for name in ('build_graph_edges', 'target_neighborhood_features',
                 's1_to_neighborhood_features', 'graph_features'):
        params = set(inspect.signature(getattr(m, name)).parameters)
        assert not (params & suspicious), f'{name} has a suspicious parameter: {params & suspicious}'
