"""Phase 4 checks: retrieval provenance derived from the existing retriever's
own reciprocal-rank encoding, plus the ANN scaffold that Phase 5 will fill in.
"""
import pytest

from point22_retrieval_provenance import FEATURE_NAMES, retrieval_provenance_features


def as_dict(bm25_ranks, ann_ranks=None):
    return dict(zip(FEATURE_NAMES, retrieval_provenance_features(bm25_ranks, ann_ranks)))


def test_feature_vector_length_matches_declared_names():
    values = retrieval_provenance_features([1.0, 0.5, 0.0, 0.0])
    assert len(values) == len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_not_retrieved_by_any_bm25_mode():
    d = as_dict([0.0, 0.0, 0.0, 0.0])
    assert d['retrieved_by_bm25'] == 0.0
    assert d['bm25_mode_agreement_count'] == 0.0
    assert d['bm25_name_rank'] == -1.0
    assert d['bm25_address_rank'] == -1.0


def test_rank_zero_round_trips_through_reciprocal_encoding():
    # rank 0 (top hit) is encoded as 1/(0+1) == 1.0 by the existing retriever
    d = as_dict([1.0, 1.0, 1.0, 1.0])
    assert d['bm25_combined_rank'] == 0.0
    assert d['bm25_name_rank'] == 0.0
    assert d['bm25_address_rank'] == 0.0
    assert d['bm25_grams_rank'] == 0.0
    assert d['bm25_mode_agreement_count'] == 4.0
    assert d['retrieved_by_bm25'] == 1.0


@pytest.mark.parametrize('rank', [0, 1, 4, 9, 19, 39])
def test_arbitrary_ranks_round_trip_through_reciprocal_encoding(rank):
    reciprocal = 1.0 / (rank + 1)
    d = as_dict([reciprocal, 0.0, 0.0, 0.0])
    assert d['bm25_combined_rank'] == float(rank)


def test_partial_mode_agreement():
    # found via combined and address queries only, not name or grams
    d = as_dict([1.0, 0.0, 0.5, 0.0])
    assert d['bm25_mode_agreement_count'] == 2.0
    assert d['retrieved_by_bm25'] == 1.0
    assert d['bm25_name_rank'] == -1.0
    assert d['bm25_address_rank'] == 1.0


def test_ann_defaults_to_not_retrieved_when_absent():
    d = as_dict([1.0, 1.0, 1.0, 1.0])  # ann_ranks omitted
    assert d['retrieved_by_ann'] == 0.0
    assert d['ann_name_rank'] == -1.0
    assert d['ann_address_rank'] == -1.0
    assert d['retrieval_agreement_count'] == 1.0  # bm25 only


def test_retrieval_agreement_count_reflects_both_mechanisms_when_ann_present():
    # ANN found this pair via its address query at rank 2 (1/(2+1)), not via name.
    d = as_dict([1.0, 1.0, 1.0, 1.0], ann_ranks=(0.0, 1.0 / 3))
    assert d['retrieved_by_ann'] == 1.0
    assert d['retrieval_agreement_count'] == 2.0
    assert d['ann_name_rank'] == -1.0
    assert d['ann_address_rank'] == 2.0


def test_ann_present_but_found_nothing_is_not_retrieved_by_ann():
    d = as_dict([1.0, 1.0, 1.0, 1.0], ann_ranks=(0.0, 0.0))
    assert d['retrieved_by_ann'] == 0.0
    assert d['retrieval_agreement_count'] == 1.0


def test_bm25_and_ann_agreement_counts_are_independent_concepts():
    # BM25 agrees across all 4 of its own sub-queries, but ANN hasn't run --
    # bm25_mode_agreement_count and retrieval_agreement_count must not conflate.
    d = as_dict([1.0, 1.0, 1.0, 1.0])
    assert d['bm25_mode_agreement_count'] == 4.0
    assert d['retrieval_agreement_count'] == 1.0
