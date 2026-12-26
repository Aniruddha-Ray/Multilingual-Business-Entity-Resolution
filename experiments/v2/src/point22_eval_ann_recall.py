#!/usr/bin/env python3
"""EXP-4 recall check (Section 15/18): BM25-only vs ANN-only vs BM25 u ANN
candidate recall and candidate volume, on a real chunk of the train split.

Setup, all streamed (Section 13), labels used only for measuring:
  1. Reservoir-sample S1 rows from train_ground_truth.tsv, including
     zero-match rows so candidate volume is measured on them too.
  2. Build a target-side haystack: every true match of the sampled S1 rows
     plus a random sample of S2/S3 distractors.
  3. Index the haystack with the unmodified production schema
     (`prepare_indexes.create_index`/`make_document`) and query it with the
     unmodified `RichRetriever` (default k) for BM25.
  4. Embed the haystack with the fitted Phase 3 spaces and query it with
     `point22_ann_retrieval.AnnIndex` for ANN.

The haystack is far smaller than the real ~10M-row target corpus, so absolute
recall is optimistic for both retrievers and ANN's candidate count is
understated; the BM25-vs-ANN comparison on the same haystack is the signal.

Example:
    python point22_eval_ann_recall.py --data ".../student_resource/dataset" \\
        --spaces experiments/v2/artifacts/point22_svd --sample-s1 2000 --distractors 200000
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import psutil

from common import norm, prepare
from point22_ann_retrieval import ADDRESS_K, NAME_K, union_candidates
from point22_haystack import build_ann_index, build_haystack, query_ann
from point22_preprocessing import is_nonlatin
from point22_svd_embeddings import SVDSpaces
from rich_matcher import RichRetriever


def bucket(n):
    return 'zero' if n == 0 else 'one' if n == 1 else 'multi'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--spaces', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=2000)
    parser.add_argument('--distractors', type=int, default=200_000)
    parser.add_argument('--name-k', type=int, default=NAME_K)
    parser.add_argument('--address-k', type=int, default=ADDRESS_K)
    parser.add_argument('--work', type=Path, default=Path('experiments/v2/artifacts/point22_phase5'))
    parser.add_argument('--seed', type=int, default=11)
    args = parser.parse_args()
    process = psutil.Process()
    timing = {}
    args.work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    missing_targets = set().union(*truth.values()) - pool.keys()
    timing['sample_and_index_seconds'] = round(time.time() - t0, 1)
    retriever = RichRetriever(index_dir)

    t0 = time.time()
    spaces = SVDSpaces.load(args.spaces)
    ann = build_ann_index(pool, spaces)
    timing['embed_pool_seconds'] = round(time.time() - t0, 1)

    query_ids = [i for i in truth if i in s1]
    query_rows = [s1[i] for i in query_ids]
    t0 = time.time()
    ann_hits, ann_scores = query_ann(ann, spaces, query_rows, args.name_k, args.address_k)
    timing['ann_query_seconds'] = round(time.time() - t0, 1)

    t0 = time.time()
    bm25_hits = [retriever.retrieve({**prepare(r), 'raw_name': r['business_name'],
                                     'raw_address': r['business_address']}) for r in query_rows]
    timing['bm25_query_seconds'] = round(time.time() - t0, 1)

    totals = defaultdict(int)
    by_bucket = defaultdict(lambda: defaultdict(int))
    by_script = defaultdict(lambda: defaultdict(int))
    examples = {'ann_only_true': [], 'bm25_only_true': [], 'missed_by_both': []}
    # Gate on ANN-added candidates only (BM25's pool is never reduced):
    # keep an added candidate iff its best cosine >= threshold AND its best
    # sub-query rank < rank_cutoff.
    thresholds = (0.0, 0.7, 0.8, 0.85, 0.9, 0.95)
    rank_cutoffs = (1, 3, 5, max(args.name_k, args.address_k))
    gate = defaultdict(lambda: [0, 0])  # (threshold, cutoff) -> [added_candidates, added_true]
    for qid, row, bm25, ann_q, ann_s in zip(query_ids, query_rows, bm25_hits, ann_hits, ann_scores):
        true = truth[qid] & pool.keys()
        B = {c['entity_id'] for c, _ in bm25}
        A = set(ann_q)
        U = set(union_candidates(bm25, ann_q))
        for eid in A - B:
            best_score = max(ann_s[eid])
            best_rank = min(round(1 / rr) - 1 for rr in ann_q[eid] if rr > 0)
            for t in thresholds:
                for cutoff in rank_cutoffs:
                    if best_score >= t and best_rank < cutoff:
                        gate[t, cutoff][0] += 1
                        gate[t, cutoff][1] += eid in true
        b = by_bucket[bucket(len(truth[qid]))]
        b['queries'] += 1
        totals['queries'] += 1
        for name, cands in (('bm25', B), ('ann', A), ('union', U)):
            totals[f'{name}_candidates'] += len(cands)
            totals[f'{name}_true_found'] += len(true & cands)
            totals[f'{name}_all_found'] += bool(true) and true <= cands
            b[f'{name}_candidates'] += len(cands)
            b[f'{name}_true_found'] += len(true & cands)
        totals['true_edges'] += len(true)
        totals['entities_with_matches'] += bool(true)
        totals['ann_added_candidates'] += len(A - B)
        totals['ann_added_true'] += len(true & (A - B))
        totals['bm25_only_true'] += len(true & (B - A))
        b['true_edges'] += len(true)
        s1_country = norm(row['country'])
        for t in true:
            script = 'nonlatin' if is_nonlatin(pool[t]['business_name']) else 'latin'
            s = by_script[script]
            s['true_edges'] += 1
            s['bm25'] += t in B
            s['ann'] += t in A
            s['union'] += t in U
            totals['true_edges_country_mismatch'] += norm(pool[t]['country']) != s1_country
            pair = {'s1': [row['business_name'], row['business_address'], row['country']],
                    'target': [t, pool[t]['business_name'], pool[t]['business_address'], pool[t]['country']]}
            key = ('ann_only_true' if t in A and t not in B else
                   'bm25_only_true' if t in B and t not in A else
                   'missed_by_both' if t not in U else None)
            if key and len(examples[key]) < 8:
                examples[key].append(pair)

    def ratio(a, b):
        return round(a / b, 4) if b else None

    q, e = totals['queries'], totals['true_edges']
    report = {
        'experiment_id': 'EXP-4-recall-chunk',
        'config': {'sample_s1': args.sample_s1, 'distractors': args.distractors, 'seed': args.seed,
                   'name_k': args.name_k, 'address_k': args.address_k, 'bm25': 'RichRetriever default k',
                   'spaces': str(args.spaces), 'ann_backend': 'exact (brute-force cosine, per country)'},
        'haystack_documents': len(pool), 'queries': q, 'true_edges_in_haystack': e,
        'targets_not_found_in_train_s2_s3': len(missing_targets),
        'true_edges_country_mismatch': totals['true_edges_country_mismatch'],
        'candidate_recall': {n: ratio(totals[f'{n}_true_found'], e) for n in ('bm25', 'ann', 'union')},
        'entity_full_recall': {n: ratio(totals[f'{n}_all_found'], totals['entities_with_matches'])
                               for n in ('bm25', 'ann', 'union')},
        'mean_candidates_per_query': {n: ratio(totals[f'{n}_candidates'], q) for n in ('bm25', 'ann', 'union')},
        'candidate_precision': {n: ratio(totals[f'{n}_true_found'], totals[f'{n}_candidates'])
                                for n in ('bm25', 'ann', 'union')},
        'ann_added_candidates_per_query': ratio(totals['ann_added_candidates'], q),
        'ann_added_true_edges': totals['ann_added_true'],
        'ann_added_precision': ratio(totals['ann_added_true'], totals['ann_added_candidates']),
        'bm25_only_true_edges': totals['bm25_only_true'],
        'gated_union': [
            {'min_cosine': t, 'rank_cutoff': cutoff,
             'added_candidates_per_query': ratio(gate[t, cutoff][0], q),
             'added_true_edges': gate[t, cutoff][1],
             'added_precision': ratio(gate[t, cutoff][1], gate[t, cutoff][0]),
             'union_recall': ratio(totals['bm25_true_found'] + gate[t, cutoff][1], e),
             'union_candidates_per_query': ratio(totals['bm25_candidates'] + gate[t, cutoff][0], q)}
            for t in thresholds for cutoff in rank_cutoffs],
        'by_match_bucket': {k: {**v, **{f'{n}_recall': ratio(v[f'{n}_true_found'], v['true_edges'])
                                        for n in ('bm25', 'ann', 'union')},
                                **{f'{n}_mean_candidates': ratio(v[f'{n}_candidates'], v['queries'])
                                   for n in ('bm25', 'ann', 'union')}}
                            for k, v in sorted(by_bucket.items())},
        'by_target_script': {k: {**v, **{f'{n}_recall': ratio(v[n], v['true_edges'])
                                         for n in ('bm25', 'ann', 'union')}}
                             for k, v in sorted(by_script.items())},
        'timing': timing, 'rss_mb': round(process.memory_info().rss / 1e6, 1),
        'examples': examples,
    }
    out = args.work / f'exp4_recall_s{args.seed}_n{args.sample_s1}_d{args.distractors}_k{args.name_k}.json'
    print(json.dumps({k: v for k, v in report.items() if k != 'examples'}, indent=2))
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'full report with examples: {out}')


if __name__ == '__main__':
    main()
