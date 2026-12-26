"""Point 22, Phase 4: retrieval provenance -- additional evidence only.

Goal (Section 4 of the brief): distinguish a candidate pair retrieved
independently by multiple retrieval *mechanisms* from one retrieved by only
one. Today the leader has exactly one mechanism -- BM25/tantivy, via
`rich_matcher.RichRetriever.retrieve` / `fast_rich_matcher.FastRichRetriever`
-- which already attaches a 4-value reciprocal-rank vector to every
candidate, one value per BM25 *sub-query mode* (combined/name/address/grams:
see `Retriever.retrieve` in matcher.py). That vector already flows into the
existing 272-dim block via `matcher.features`'s trailing `out += ranks`.

This module does not recompute retrieval or duplicate that logic. It takes
the same `ranks` tuple the frozen retriever already produces for a candidate
and turns it into explicit, named evidence: whether BM25 found the pair at
all, per-mode rank (recovered from the existing reciprocal-rank encoding),
and how many of the four BM25 sub-queries agreed on it. That agreement count
across BM25's own sub-queries is a different thing from
`retrieval_agreement_count`, which counts agreement across retrieval
*mechanisms* (BM25 vs. ANN) -- see the two counts below.

ANN retrieval doesn't exist until Phase 5. `ann_ranks=None` (the default)
yields "not retrieved by ANN" for every ANN column, which keeps
`FEATURE_NAMES`'s shape and order stable now; Phase 5 only has to start
passing real `(name_rank, address_rank)` values in, not change the schema.
"""

BM25_MODES = ('combined', 'name', 'address', 'grams')  # matcher.Retriever.retrieve's mode order

FEATURE_NAMES = [
    'retrieved_by_bm25', 'retrieved_by_ann', 'retrieval_agreement_count',
    'bm25_name_rank', 'bm25_address_rank', 'bm25_combined_rank', 'bm25_grams_rank',
    'bm25_mode_agreement_count',
    'ann_name_rank', 'ann_address_rank',
]

NOT_RETRIEVED_RANK = -1.0  # sentinel distinct from any real rank (>= 0)


def _reciprocal_to_rank(value):
    """Invert the retriever's `1/(rank+1)` encoding; 0 means "not retrieved"."""
    return round(1.0 / value) - 1.0 if value > 0 else NOT_RETRIEVED_RANK


def retrieval_provenance_features(bm25_ranks, ann_ranks=None):
    """bm25_ranks: the 4-value reciprocal-rank vector the existing retriever
    already attaches to a candidate, in (combined, name, address, grams)
    order (see `Retriever.retrieve`/`RichRetriever.retrieve`). ann_ranks: an
    optional `(name_rank, address_rank)` pair once Phase 5's ANN retriever
    exists; None means ANN either wasn't run yet or didn't find this pair.

    Returns floats in `FEATURE_NAMES` order -- additional evidence, appended
    alongside the existing 272 + Phase 2 + Phase 3 dims.
    """
    found_by_bm25_mode = [r > 0 for r in bm25_ranks]
    retrieved_by_bm25 = float(any(found_by_bm25_mode))
    retrieved_by_ann = float(ann_ranks is not None and any(r > 0 for r in ann_ranks))
    ann_name_rank = _reciprocal_to_rank(ann_ranks[0]) if ann_ranks else NOT_RETRIEVED_RANK
    ann_address_rank = _reciprocal_to_rank(ann_ranks[1]) if ann_ranks else NOT_RETRIEVED_RANK
    return [
        retrieved_by_bm25,
        retrieved_by_ann,
        retrieved_by_bm25 + retrieved_by_ann,  # agreement across MECHANISMS (BM25 vs ANN)
        _reciprocal_to_rank(bm25_ranks[BM25_MODES.index('name')]),
        _reciprocal_to_rank(bm25_ranks[BM25_MODES.index('address')]),
        _reciprocal_to_rank(bm25_ranks[BM25_MODES.index('combined')]),
        _reciprocal_to_rank(bm25_ranks[BM25_MODES.index('grams')]),
        float(sum(found_by_bm25_mode)),  # agreement across BM25's own sub-query MODES
        ann_name_rank,
        ann_address_rank,
    ]
