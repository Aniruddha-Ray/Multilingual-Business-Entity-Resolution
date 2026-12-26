"""ANN-as-evidence checks: batched pool features agree with the per-pair
Phase 3 features, and pool rank/gap behave as documented."""
import numpy as np
import pytest

from point22_ann_evidence import (
    GLOBAL_FEATURE_NAMES, POOL_FEATURE_NAMES, _rank_and_gap, global_features, similarity_and_pool_features,
)
from point22_svd_embeddings import SVDSpaces, fit_space, svd_features

NAMES = ['acme corp', 'acme corporation', 'zephyr holdings', 'quokka bakery', 'globex industries', 'initech llc']
ADDRESSES = ['1 main st springfield', '25 north road mumbai', '87 park street kolkata', '135 lee avenue marietta']


@pytest.fixture(scope='module')
def spaces():
    nv, ns = fit_space(NAMES, (2, 4), svd_dim=4, min_df=1, max_features=2000)
    av, as_ = fit_space(ADDRESSES, (3, 5), svd_dim=3, min_df=1, max_features=2000)
    return SVDSpaces(nv, ns, av, as_)


QUERY = {'raw_name': 'Acme Corp', 'raw_address': '1 Main St, Springfield'}
CANDIDATES = [
    {'raw_name': 'Acme Corporation', 'raw_address': '1 Main St, Springfield'},
    {'raw_name': 'Quokka Bakery', 'raw_address': '87 Park Street, Kolkata'},
    {'raw_name': 'Acme Corp', 'raw_address': ''},
]


def test_batched_similarity_equals_per_pair_phase3_features(spaces):
    similarity, _ = similarity_and_pool_features(QUERY, CANDIDATES, spaces)
    for row, candidate in zip(similarity, CANDIDATES):
        assert row == pytest.approx(svd_features(QUERY, candidate, spaces), abs=1e-5)


def test_pool_block_shape_and_best_candidate_has_rank_zero_and_zero_gap(spaces):
    similarity, pool = similarity_and_pool_features(QUERY, CANDIDATES, spaces)
    assert pool.shape == (3, len(POOL_FEATURE_NAMES))
    best = int(np.argmax(similarity[:, 0]))
    assert pool[best, 0] == 0.0 and pool[best, 1] == pytest.approx(0.0, abs=1e-6)


def test_missing_address_gets_zero_address_similarity(spaces):
    similarity, _ = similarity_and_pool_features(QUERY, CANDIDATES, spaces)
    assert similarity[2, 1] == 0.0
    assert similarity[2, 2] == pytest.approx(similarity[2, 0])  # combined falls back to name


def test_empty_pool(spaces):
    similarity, pool = similarity_and_pool_features(QUERY, [], spaces)
    assert similarity.shape == (0, 3) and pool.shape == (0, len(POOL_FEATURE_NAMES))


def test_rank_and_gap_ties_share_the_better_rank():
    rank, gap = _rank_and_gap(np.array([0.5, 0.9, 0.9, 0.1], dtype=np.float32))
    assert rank.tolist() == [2.0, 0.0, 0.0, 3.0]
    assert gap == pytest.approx([0.4, 0.0, 0.0, 0.8])


def test_global_features_only_ann_columns():
    both = dict(zip(GLOBAL_FEATURE_NAMES, global_features([1.0, 1.0, 0.0, 0.0], (0.5, 0.0))))
    bm25_only = dict(zip(GLOBAL_FEATURE_NAMES, global_features([1.0, 1.0, 0.0, 0.0], None)))
    assert both == {'retrieved_by_ann': 1.0, 'retrieval_agreement_count': 2.0,
                    'ann_name_rank': 1.0, 'ann_address_rank': -1.0}
    assert bm25_only['retrieved_by_ann'] == 0.0 and bm25_only['retrieval_agreement_count'] == 1.0
