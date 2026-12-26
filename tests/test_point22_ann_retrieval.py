"""Phase 5 checks: exact embedding-space retrieval and BM25 u ANN union."""
import numpy as np
import pytest

from point22_ann_retrieval import AnnIndex, union_candidates
from point22_retrieval_provenance import FEATURE_NAMES, retrieval_provenance_features


def make_index():
    ids = ['S2-a', 'S2-b', 'S2-c', 'S3-d']
    countries = ['us', 'us', 'us', 'india']
    names = np.array([[1, 0], [0.9, 0.1], [0, 1], [1, 0]], dtype=np.float32)
    addresses = np.array([[1, 0], [0, 1], [0.7, 0.7], [1, 0]], dtype=np.float32)
    return AnnIndex(ids, countries, names, addresses, [True, True, False, True])


def test_name_neighbours_are_ranked_by_cosine_and_country_filtered():
    hits = make_index().search_batch(np.array([[1, 0]]), np.array([[1, 0]]), [True], ['us'],
                                     name_k=2, address_k=1)[0]
    assert 'S3-d' not in hits  # other country, even though its vectors are identical
    assert hits['S2-a'][0] == 1.0  # name rank 0
    assert hits['S2-b'][0] == 0.5  # name rank 1
    assert 'S2-c' not in hits


def test_address_subquery_skips_targets_without_address():
    hits = make_index().search_batch(np.array([[0, 1]]), np.array([[0.7, 0.7]]), [True], ['us'],
                                     name_k=1, address_k=3)[0]
    assert 'S2-c' in hits and hits['S2-c'][1] == 0.0  # found by name only; no address to match
    assert hits['S2-a'][1] > 0 and hits['S2-b'][1] > 0


def test_query_without_address_runs_name_subquery_only():
    hits = make_index().search_batch(np.array([[1, 0]]), np.array([[0, 0]]), [False], ['us'],
                                     name_k=1, address_k=3)[0]
    assert list(hits) == ['S2-a']
    assert hits['S2-a'] == (1.0, 0.0)


def test_with_scores_returns_parallel_cosines():
    hits, scores = make_index().search_batch(np.array([[1, 0]]), np.array([[1, 0]]), [True], ['us'],
                                             name_k=2, address_k=1, with_scores=True)
    assert set(hits[0]) == set(scores[0])
    assert scores[0]['S2-a'] == pytest.approx((1.0, 1.0))
    assert scores[0]['S2-b'][0] == pytest.approx(0.9 / np.hypot(0.9, 0.1))
    assert scores[0]['S2-b'][1] == 0.0  # not in the address top-1


def test_unknown_country_returns_no_hits():
    assert make_index().search_batch(np.array([[1, 0]]), np.array([[1, 0]]), [True], ['france']) == [{}]


def test_union_keeps_every_bm25_candidate_and_only_adds():
    bm25 = [({'entity_id': 'S2-a'}, [1.0, 1.0, 0.0, 0.0]), ({'entity_id': 'S2-x'}, [0.5, 0.0, 0.0, 0.0])]
    ann = {'S2-a': (1.0, 0.0), 'S2-new': (0.5, 0.0)}
    merged = union_candidates(bm25, ann)
    assert set(merged) == {'S2-a', 'S2-x', 'S2-new'}
    assert merged['S2-x'] == ([0.5, 0.0, 0.0, 0.0], None)
    assert merged['S2-new'] == ([0.0, 0.0, 0.0, 0.0], (0.5, 0.0))


def test_union_output_feeds_phase4_provenance():
    bm25 = [({'entity_id': 'S2-a'}, [1.0, 1.0, 0.0, 0.0])]
    merged = union_candidates(bm25, {'S2-a': (1.0, 0.0), 'S2-new': (0.0, 1.0)})
    both = dict(zip(FEATURE_NAMES, retrieval_provenance_features(*merged['S2-a'])))
    ann_only = dict(zip(FEATURE_NAMES, retrieval_provenance_features(*merged['S2-new'])))
    assert both['retrieval_agreement_count'] == 2.0
    assert ann_only['retrieved_by_bm25'] == 0.0 and ann_only['retrieved_by_ann'] == 1.0
    assert ann_only['ann_address_rank'] == 0.0
