#!/usr/bin/env python3
"""Validate a fitted Point 22 SVD space: does cosine similarity separate real
ground-truth matches from random pairs? (Section 18/19 -- must be checked
before candidate recall or ANN retrieval is ever considered, per the brief:
"Do not assume a component improves F0.5 merely because it improves recall.")

Streams train_ground_truth.tsv and the three source TSVs; only ever holds a
few thousand sampled records in memory (Section 13). One sequential pass per
source file to resolve the ids the sampled ground-truth rows need, plus a
small random pool from S2/S3 for the random-pair baseline.

Example:
    python point22_validate_svd.py \\
        --data ".../student_resource/dataset" --split train \\
        --spaces experiments/v2/artifacts/point22_svd --sample-gt-rows 2000
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from common import normalize_address, rows
from point22_preprocessing import alias_form, clean_address_junk
from point22_svd_embeddings import SVDSpaces, cosine


def sample_ground_truth(path, n, seed):
    rng = random.Random(seed)
    reservoir = []
    for i, row in enumerate(rows(path)):
        if not row.get('matched_entity_ids'):
            continue
        if len(reservoir) < n:
            reservoir.append(row)
        else:
            j = rng.randint(0, i)
            if j < n:
                reservoir[j] = row
    return reservoir


def collect_records(path, needed_ids, random_pool_size, seed):
    rng = random.Random(seed)
    found, pool = {}, []
    remaining = set(needed_ids)
    probability = min(1.0, (random_pool_size * 20) / 5_000_000)
    for r in rows(path):
        eid = r['entity_id']
        if eid in remaining:
            found[eid] = r
            remaining.discard(eid)
        if len(pool) < random_pool_size and rng.random() < probability:
            pool.append(r)
    return found, pool


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    parser.add_argument('--spaces', type=Path, required=True)
    parser.add_argument('--sample-gt-rows', type=int, default=2000)
    parser.add_argument('--random-pool-size', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    spaces = SVDSpaces.load(args.spaces)
    gt_path = Path(args.data) / args.split / f'{args.split}_ground_truth.tsv'
    gt = sample_ground_truth(gt_path, args.sample_gt_rows, args.seed)
    print(f'sampled ground-truth rows: {len(gt)}')

    s1_needed, targets = set(), []
    for row in gt:
        s1_needed.add(row['source1_entity_id'])
        first_match = row['matched_entity_ids'].split(',')[0]
        targets.append((row['source1_entity_id'], first_match))
    s2_needed = {t for _, t in targets if t.startswith('S2')}
    s3_needed = {t for _, t in targets if t.startswith('S3')}

    s1_records, _ = collect_records(Path(args.data) / args.split / f'{args.split}_source1.tsv', s1_needed, 0, args.seed)
    s2_records, s2_pool = collect_records(Path(args.data) / args.split / f'{args.split}_source2.tsv',
                                           s2_needed, args.random_pool_size, args.seed)
    s3_records, s3_pool = collect_records(Path(args.data) / args.split / f'{args.split}_source3.tsv',
                                           s3_needed, args.random_pool_size, args.seed + 1)
    random_pool = s2_pool + s3_pool
    print(f'resolved s1={len(s1_records)} s2_targets={len(s2_records)} s3_targets={len(s3_records)} '
          f'random_pool={len(random_pool)}')

    def record_view(r):
        return {'raw_name': r['business_name'], 'raw_address': r['business_address']}

    def resolve(eid):
        if eid.startswith('S2'):
            return s2_records.get(eid)
        return s3_records.get(eid)

    def addr_text(r):
        return normalize_address(clean_address_junk(r['raw_address'])) if r['raw_address'] else ''

    # Batch every text through the vectorizer/SVD once (vectorized sparse-matrix
    # ops), instead of one string at a time -- the latter was the bottleneck in
    # an earlier run of this script (still running after 10+ minutes on 2000 pairs).
    true_pairs = [(record_view(s1_records[s1_id]), record_view(resolve(target_id))) for s1_id, target_id in targets
                  if s1_id in s1_records and resolve(target_id) is not None]
    rng = random.Random(args.seed + 2)
    s1_list = list(s1_records.values())
    n_random = min(len(s1_list), len(random_pool), args.sample_gt_rows)
    random_pairs = [(record_view(rng.choice(s1_list)), record_view(rng.choice(random_pool))) for _ in range(n_random)]

    def batch_cosines(pairs, embed_fn, text_fn):
        texts_a = [text_fn(a) for a, _ in pairs]
        texts_b = [text_fn(b) for _, b in pairs]
        keep = [i for i in range(len(pairs)) if texts_a[i] and texts_b[i]]
        if not keep:
            return []
        va = embed_fn([texts_a[i] for i in keep])
        vb = embed_fn([texts_b[i] for i in keep])
        return [cosine(va[j], vb[j]) for j in range(len(keep))]

    name_text = lambda r: alias_form(r['raw_name'])  # noqa: E731
    true_name_sims = batch_cosines(true_pairs, spaces.name_embed, name_text)
    true_addr_sims = batch_cosines(true_pairs, spaces.address_embed, addr_text)
    random_name_sims = batch_cosines(random_pairs, spaces.name_embed, name_text)
    random_addr_sims = batch_cosines(random_pairs, spaces.address_embed, addr_text)

    def summarize(name, values):
        arr = np.array(values, dtype=np.float64)
        return {'n': len(arr), 'mean': round(float(arr.mean()), 4) if len(arr) else None,
                'median': round(float(np.median(arr)), 4) if len(arr) else None,
                'std': round(float(arr.std()), 4) if len(arr) else None}

    report = {
        'true_name_svd_cosine': summarize('true_name', true_name_sims),
        'random_name_svd_cosine': summarize('random_name', random_name_sims),
        'true_address_svd_cosine': summarize('true_addr', true_addr_sims),
        'random_address_svd_cosine': summarize('random_addr', random_addr_sims),
    }
    if report['true_name_svd_cosine']['mean'] is not None and report['random_name_svd_cosine']['mean'] is not None:
        report['name_separation'] = round(
            report['true_name_svd_cosine']['mean'] - report['random_name_svd_cosine']['mean'], 4)
    if report['true_address_svd_cosine']['mean'] is not None and report['random_address_svd_cosine']['mean'] is not None:
        report['address_separation'] = round(
            report['true_address_svd_cosine']['mean'] - report['random_address_svd_cosine']['mean'], 4)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
