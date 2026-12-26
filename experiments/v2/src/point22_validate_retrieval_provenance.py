#!/usr/bin/env python3
"""Real-data integration check for Phase 4: builds a small tantivy index from
a chunk of the real train data using the existing, unmodified `build_index`
(dev variant, supports --limit), runs the existing, unmodified
`rich_matcher.RichRetriever.retrieve` against real S1 rows, and feeds its
`ranks` output through `point22_retrieval_provenance.retrieval_provenance_features`
to confirm the extraction reflects genuine retrieval behavior end to end.

Nothing frozen is modified or re-implemented here; this only calls the
existing retriever and inspects what it already returns.

Example:
    python point22_validate_retrieval_provenance.py \\
        --data ".../student_resource/dataset" --limit 20000 --queries 10
"""
import argparse
import itertools
import json
from pathlib import Path

from common import prepare, rows
from point22_retrieval_provenance import FEATURE_NAMES, retrieval_provenance_features
# `RichRetriever.retrieve` (unmodified) expects the PRODUCTION index schema
# (a stored `raw` bytes field), which is built by `prepare_indexes.py`, not
# the dev-only `build_index.py` (matcher/RichRetriever's own dev harness has
# no `raw` field). Reused here, unmodified, just bounded with islice, since
# `prepare_indexes.build_index` has no --limit and would index the full
# multi-million-row split.
from prepare_indexes import create_index, make_document
from rich_matcher import RichRetriever


def build_bounded_index(data, split, sources, limit, path):
    if (path / 'complete.json').exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    index = create_index(path)
    writer = index.writer(heap_size=512_000_000, num_threads=1)
    count = 0
    for source in sources:
        for record in itertools.islice(rows(Path(data) / split / f'{split}_source{source}.tsv'), limit):
            writer.add_document(make_document(record))
            count += 1
    writer.commit()
    writer.wait_merging_threads()
    (path / 'complete.json').write_text(json.dumps({'documents': count}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'test'), default='test')
    parser.add_argument('--limit', type=int, default=10_000, help='Rows indexed per source (2 and 3)')
    parser.add_argument('--queries', type=int, default=10, help='Real S1 rows to query with')
    parser.add_argument('--index-dir', type=Path, default=Path('experiments/v2/artifacts/point22_phase4_smoke_index'))
    args = parser.parse_args()

    build_bounded_index(args.data, args.split, (2, 3), args.limit, args.index_dir)
    retriever = RichRetriever(args.index_dir, k=20)
    print(f'index documents (searcher): {retriever.searcher.num_docs}')

    s1_path = Path(args.data) / args.split / f'{args.split}_source1.tsv'
    summary = {'queries': 0, 'candidates': 0, 'retrieved_by_bm25_count': 0, 'mode_agreement_histogram': {}}
    for raw in itertools.islice(rows(s1_path), args.queries):
        r = prepare(raw)
        candidates = retriever.retrieve(r)
        summary['queries'] += 1
        for candidate, ranks in candidates:
            summary['candidates'] += 1
            features = dict(zip(FEATURE_NAMES, retrieval_provenance_features(ranks)))
            assert features['retrieved_by_bm25'] == 1.0, 'every candidate the retriever returns must be BM25-found'
            for name in ('bm25_name_rank', 'bm25_address_rank', 'bm25_combined_rank', 'bm25_grams_rank'):
                assert features[name] == -1.0 or features[name] >= 0.0
            summary['retrieved_by_bm25_count'] += int(features['retrieved_by_bm25'])
            count = int(features['bm25_mode_agreement_count'])
            summary['mode_agreement_histogram'][count] = summary['mode_agreement_histogram'].get(count, 0) + 1
    print(json.dumps(summary, indent=2))
    print('OK: provenance features derived from real retrieval output passed all invariant checks.')


if __name__ == '__main__':
    main()
