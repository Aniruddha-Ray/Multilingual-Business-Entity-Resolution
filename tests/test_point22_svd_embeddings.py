"""Phase 3 checks: SVD embedding plumbing, on tiny synthetic corpora (fast,
no dependency on the real dataset -- the real-data separation numbers are
reported separately via point22_fit_svd.py / point22_validate_svd.py)."""
import numpy as np
import pytest

from point22_svd_embeddings import SVDSpaces, cosine, embed, fit_space, svd_features

NAME_CORPUS = [
    'acme corp', 'acme corporation', 'zephyr holdings', 'quokka bakery',
    'balaji consultants', 'white power trading', 'globex industries', 'initech llc',
]
ADDRESS_CORPUS = [
    '1 main st springfield', '25 north road mumbai', '87 park street kolkata',
    '135 lee avenue marietta', '2621 cotten road tyler', '11 mg road bangalore',
]


@pytest.fixture(scope='module')
def spaces():
    name_vectorizer, name_svd = fit_space(NAME_CORPUS, (2, 4), svd_dim=4, min_df=1, max_features=2000)
    address_vectorizer, address_svd = fit_space(ADDRESS_CORPUS, (3, 5), svd_dim=4, min_df=1, max_features=2000)
    return SVDSpaces(name_vectorizer, name_svd, address_vectorizer, address_svd)


def test_embed_shape_matches_svd_dim(spaces):
    vectors = embed(['acme corp', 'acme corporation'], spaces.name_vectorizer, spaces.name_svd)
    assert vectors.shape == (2, spaces.name_svd.n_components)


def test_cosine_of_identical_vectors_is_one():
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine(v, v) == pytest.approx(1.0, abs=1e-5)


def test_cosine_of_zero_vector_is_zero():
    v = np.zeros(3, dtype=np.float32)
    w = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert cosine(v, w) == 0.0


def test_similar_names_score_higher_than_unrelated_names(spaces):
    va, vb = embed(['acme corp', 'acme corporation'], spaces.name_vectorizer, spaces.name_svd)
    vc = embed(['quokka bakery'], spaces.name_vectorizer, spaces.name_svd)[0]
    assert cosine(va, vb) > cosine(va, vc)


def test_svd_features_returns_three_values_in_declared_order(spaces):
    a = {'raw_name': 'Acme Corp', 'raw_address': '1 Main St, Springfield'}
    b = {'raw_name': 'Acme Corporation', 'raw_address': '1 Main St, Springfield'}
    values = svd_features(a, b, spaces)
    assert len(values) == 3
    for v in values:
        assert -1.0 - 1e-6 <= v <= 1.0 + 1e-6


def test_svd_features_handles_missing_address_without_crashing(spaces):
    a = {'raw_name': 'Acme Corp', 'raw_address': ''}
    b = {'raw_name': 'Acme Corporation', 'raw_address': '1 Main St, Springfield'}
    name_sim, address_sim, combined_sim = svd_features(a, b, spaces)
    assert address_sim == 0.0
    assert combined_sim == name_sim


def test_save_and_load_round_trip(spaces, tmp_path):
    spaces.save(tmp_path / 'spaces')
    reloaded = SVDSpaces.load(tmp_path / 'spaces')
    a = {'raw_name': 'Acme Corp', 'raw_address': '1 Main St, Springfield'}
    b = {'raw_name': 'Acme Corporation', 'raw_address': '1 Main St, Springfield'}
    assert svd_features(a, b, spaces) == svd_features(a, b, reloaded)
