"""Point 22, Phase 5: embedding-space retrieval as a second, complementary
retrieval mechanism. BM25 stays; this only adds candidates to its pool.

    S1 --- existing BM25 (RichRetriever, unmodified) ---+
    S1 --- nearest neighbours in Phase 3 SVD spaces ----+--> candidate UNION

Two sub-queries, mirroring BM25's per-mode structure and Phase 4's schema:
top-k in the name space and top-k in the address space. Each hit carries a
`1/(rank+1)` reciprocal rank per sub-query (0 = not found by that
sub-query), the same encoding `RichRetriever.retrieve` uses, so the hits
pass directly into `point22_retrieval_provenance` as `ann_ranks`.

Candidates are restricted to the query's own country, as BM25 does
(`RichRetriever.retrieve` drops any document whose country differs).

Backend: exact search (a chunked matrix product over L2-normalized vectors,
split by country). No ANN library (faiss/hnswlib/annoy) is installed in this
environment, and adding one is a dependency decision, so this backend gives
exact neighbours: an upper bound on what any approximate index could recall,
and therefore the right thing to measure recall with. It is fine for
evaluation-sized pools, but full-corpus scale (~10M S2+S3 rows) needs a real
ANN index; `AnnIndex.search_batch` is the only method that would change.
"""
import numpy as np

USE_ANN_RETRIEVAL = False  # Section 20: off by default; nothing in the frozen pipeline calls this

NAME_K = 20
ADDRESS_K = 20


def l2_normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class AnnIndex:
    """Exact cosine top-k over target-side (S2/S3) embeddings, per country."""

    def __init__(self, entity_ids, countries, name_vectors, address_vectors, address_present):
        self.entity_ids = np.asarray(entity_ids, dtype=object)
        countries = np.asarray(countries, dtype=object)
        name_vectors = l2_normalize(name_vectors)
        address_vectors = l2_normalize(address_vectors)
        address_present = np.asarray(address_present, dtype=bool)
        self.partitions = {}
        for country in np.unique(countries):
            rows = np.flatnonzero(countries == country)
            self.partitions[country] = (rows, name_vectors[rows], address_vectors[rows], address_present[rows])

    def _top_k(self, queries, targets, k, valid=None, score_budget=64_000_000):
        """(row indices into `targets`, cosine scores) of the k best per query, best first.

        Queries are processed in chunks sized so the dense score block stays
        under `score_budget` float32 cells (~256MB), whatever the partition size.
        """
        k = min(k, len(targets))
        chunk = max(1, score_budget // max(1, len(targets)))
        indices = np.empty((len(queries), k), dtype=np.int64)
        values = np.empty((len(queries), k), dtype=np.float32)
        for start in range(0, len(queries), chunk):
            scores = queries[start:start + chunk] @ targets.T
            if valid is not None:
                scores[:, ~valid] = -np.inf
            best = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            order = np.take_along_axis(scores, best, axis=1).argsort(axis=1)[:, ::-1]
            best = np.take_along_axis(best, order, axis=1)
            indices[start:start + chunk] = best
            values[start:start + chunk] = np.take_along_axis(scores, best, axis=1)
        return indices, values

    def search_batch(self, name_queries, address_queries, address_query_present, countries,
                     name_k=NAME_K, address_k=ADDRESS_K, with_scores=False):
        """Returns one dict per query: {entity_id: (name_reciprocal_rank, address_reciprocal_rank)}.

        With `with_scores=True`, returns `(hits, scores)` where `scores` is a
        parallel list of {entity_id: (name_cosine, address_cosine)} (0.0 when
        that sub-query didn't return the target), for thresholding/analysis.

        Address sub-query runs only when the query has an address, and only
        over targets that have one, so a missing address can never "match"
        another missing address.
        """
        name_queries = l2_normalize(name_queries)
        address_queries = l2_normalize(address_queries)
        address_query_present = np.asarray(address_query_present, dtype=bool)
        countries = np.asarray(countries, dtype=object)
        results = [dict() for _ in range(len(name_queries))]
        scores = [dict() for _ in range(len(name_queries))]
        for country in np.unique(countries):
            if country not in self.partitions:
                continue
            q = np.flatnonzero(countries == country)
            rows, names, addresses, present = self.partitions[country]
            for local, hit, value in zip(q, *self._top_k(name_queries[q], names, name_k)):
                for rank, (j, s) in enumerate(zip(hit, value)):
                    eid = self.entity_ids[rows[j]]
                    results[local][eid] = [1.0 / (rank + 1), 0.0]
                    scores[local][eid] = [float(s), 0.0]
            qa = q[address_query_present[q]]
            if len(qa) and present.any():
                for local, hit, value in zip(qa, *self._top_k(address_queries[qa], addresses, address_k,
                                                              valid=present)):
                    for rank, (j, s) in enumerate(zip(hit, value)):
                        if not present[j]:
                            continue
                        eid = self.entity_ids[rows[j]]
                        results[local].setdefault(eid, [0.0, 0.0])[1] = 1.0 / (rank + 1)
                        scores[local].setdefault(eid, [0.0, 0.0])[1] = float(s)
        hits = [{eid: tuple(v) for eid, v in r.items()} for r in results]
        if with_scores:
            return hits, [{eid: tuple(v) for eid, v in r.items()} for r in scores]
        return hits


def union_candidates(bm25_hits, ann_hits):
    """bm25_hits: [(candidate_dict, bm25_ranks)] as returned by
    `RichRetriever.retrieve`; ann_hits: {entity_id: ann_ranks} for the same
    query. Returns {entity_id: (bm25_ranks, ann_ranks_or_None)}, BM25 first,
    so every BM25 candidate is kept unchanged and ANN only adds.

    ANN-only candidates carry bm25_ranks of all zeros; their records still
    have to be fetched (e.g. from the tantivy index by entity_id) before
    pairwise features can be computed for them.
    """
    merged = {c['entity_id']: (list(ranks), ann_hits.get(c['entity_id'])) for c, ranks in bm25_hits}
    for eid, ann_ranks in ann_hits.items():
        if eid not in merged:
            merged[eid] = ([0.0, 0.0, 0.0, 0.0], ann_ranks)
    return merged
