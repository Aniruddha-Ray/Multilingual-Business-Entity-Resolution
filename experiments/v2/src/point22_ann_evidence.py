"""Point 22: ANN as pairwise evidence on EXISTING BM25 candidates.

ANN never adds candidates here (Phase 5 decision: BM25 ∪ ANN adds ~50%
candidate volume for ~0.1-0.2 pts recall). It only describes candidates BM25
already produced:

    S1 -> existing BM25 -> existing candidates -> ANN evidence per candidate

Three blocks, none duplicating existing columns:

  similarity  `point22_svd_embeddings.FEATURE_NAMES` (name/address/combined
              SVD cosine). What the brief calls ann_name/address/combined
              similarity is exactly this value, so the Phase 3 columns are
              reused, not re-emitted under a second name.
  pool-local  Where the candidate sits among its own BM25 pool on each cosine:
              rank (0 = best) and gap to the pool's best. Needs no global
              index, so it's cheap at any corpus size.
  global      Where the candidate sits among the query's nearest neighbours
              across the whole target corpus: Phase 4's ANN provenance columns
              (retrieved_by_ann, ann_name_rank, ann_address_rank,
              retrieval_agreement_count) filled from an `AnnIndex` search.
              Needs a corpus-wide ANN index, which is the expensive part.
"""
import numpy as np

from point22_retrieval_provenance import FEATURE_NAMES as PROVENANCE_NAMES
from point22_retrieval_provenance import retrieval_provenance_features
from point22_svd_embeddings import address_text, name_text

POOL_FEATURE_NAMES = [
    'ann_name_pool_rank', 'ann_name_gap_to_best',
    'ann_address_pool_rank', 'ann_address_gap_to_best',
    'ann_combined_pool_rank', 'ann_combined_gap_to_best',
]
# Only the ANN-derived provenance columns; the BM25 ones already sit in the
# existing feature vector as the retriever's reciprocal-rank block.
GLOBAL_FEATURE_NAMES = ['retrieved_by_ann', 'retrieval_agreement_count', 'ann_name_rank', 'ann_address_rank']
_GLOBAL_INDEX = [PROVENANCE_NAMES.index(n) for n in GLOBAL_FEATURE_NAMES]


def _cosines(query_vector, candidate_vectors):
    q = query_vector / (np.linalg.norm(query_vector) or 1.0)
    norms = np.linalg.norm(candidate_vectors, axis=1)
    norms[norms == 0] = 1.0
    return (candidate_vectors @ q) / norms


def _rank_and_gap(values):
    # rank 0 = best in pool; ties share the better rank
    order = np.sort(values)[::-1]
    rank = np.searchsorted(-order, -values, side='left').astype(np.float32)
    return rank, (values.max() - values).astype(np.float32)


def similarity_and_pool_features(query, candidates, spaces):
    """query: record with raw_name/raw_address; candidates: list of records
    with raw_name/raw_address (BM25 order). Returns (similarity [n, 3],
    pool [n, 6]) matching `point22_svd_embeddings.FEATURE_NAMES` and
    `POOL_FEATURE_NAMES`. One embed call per space for the whole pool.
    """
    n = len(candidates)
    if n == 0:
        return np.empty((0, 3), np.float32), np.empty((0, len(POOL_FEATURE_NAMES)), np.float32)
    names = spaces.name_embed([name_text(query['raw_name'])] + [name_text(c['raw_name']) for c in candidates])
    name_sim = _cosines(names[0], names[1:])

    query_address = address_text(query['raw_address'])
    candidate_addresses = [address_text(c['raw_address']) for c in candidates]
    has_address = np.array([bool(query_address and a) for a in candidate_addresses])
    address_sim = np.zeros(n, np.float32)
    if has_address.any():
        texts = [query_address] + [a for a, keep in zip(candidate_addresses, has_address) if keep]
        vectors = spaces.address_embed(texts)
        address_sim[has_address] = _cosines(vectors[0], vectors[1:])
    combined = np.where(has_address, (name_sim + address_sim) / 2, name_sim)

    similarity = np.column_stack([name_sim, address_sim, combined]).astype(np.float32)
    pool = np.column_stack([part for values in (name_sim, address_sim, combined)
                            for part in _rank_and_gap(values)]).astype(np.float32)
    return similarity, pool


def global_features(bm25_ranks, ann_ranks):
    """bm25_ranks: the retriever's 4-value reciprocal-rank vector for one
    candidate; ann_ranks: that candidate's entry in the query's `AnnIndex`
    hits (None if ANN didn't return it). Returns `GLOBAL_FEATURE_NAMES` values."""
    values = retrieval_provenance_features(bm25_ranks, ann_ranks)
    return [values[i] for i in _GLOBAL_INDEX]
