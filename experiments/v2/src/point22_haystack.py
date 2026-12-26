"""Shared real-data evaluation haystack for Point 22 experiments.

A bounded, reproducible stand-in for the ~10M-row target corpus: a
reservoir sample of S1 rows from train_ground_truth.tsv (zero-match rows
included), every true match of those rows, and a Bernoulli sample of S2/S3
distractors -- indexed with the unmodified production schema
(`prepare_indexes.create_index`/`make_document`) so the unmodified
production retrievers can query it. Labels are used only to pick which rows
enter the haystack and to score experiments, never as features.

The index directory name encodes (seed, sample size, distractors), and the
sampling order is fixed, so a cached index always matches the pool rebuilt
from the same arguments.
"""
import json
import random
from pathlib import Path

import numpy as np

from common import norm, rows
from point22_ann_retrieval import AnnIndex
from point22_svd_embeddings import address_text, name_text
from prepare_indexes import create_index, make_document

TRAIN_TARGET_ROWS = 5_034_616 + 5_285_603


def reservoir(iterable, n, rng):
    sample = []
    for i, item in enumerate(iterable):
        if len(sample) < n:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < n:
                sample[j] = item
    return sample


def split_ids(value):
    return [x for x in (value or '').split(',') if x]


def build_haystack(data, sample_s1, distractors, seed, work):
    """Returns (truth {s1_id: set(target_ids)}, s1 {s1_id: row}, pool {target_id: row}, index_dir)."""
    rng = random.Random(seed)
    train = Path(data) / 'train'
    gt = reservoir(rows(train / 'train_ground_truth.tsv'), sample_s1, rng)
    truth = {r['source1_entity_id']: set(split_ids(r['matched_entity_ids'])) for r in gt}
    needed = set().union(*truth.values())
    s1 = {r['entity_id']: r for r in rows(train / 'train_source1.tsv') if r['entity_id'] in truth}
    probability = distractors / TRAIN_TARGET_ROWS
    pool = {}
    for source in (2, 3):
        for r in rows(train / f'train_source{source}.tsv'):
            if r['entity_id'] in needed or rng.random() < probability:
                pool[r['entity_id']] = r

    index_dir = Path(work) / f'haystack_index_s{seed}_n{sample_s1}_d{distractors}'
    if not (index_dir / 'complete.json').exists():
        index_dir.mkdir(parents=True, exist_ok=True)
        index = create_index(index_dir)
        writer = index.writer(heap_size=512_000_000, num_threads=1)
        for r in pool.values():
            writer.add_document(make_document(r))
        writer.commit()
        writer.wait_merging_threads()
        (index_dir / 'complete.json').write_text(json.dumps({'documents': len(pool)}))
    elif json.loads((index_dir / 'complete.json').read_text())['documents'] != len(pool):
        raise ValueError(f'Cached haystack index does not match the rebuilt pool: {index_dir}')
    return truth, s1, pool, index_dir


def embed_in_batches(fn, texts, batch=50_000):
    return np.vstack([fn(texts[i:i + batch]) for i in range(0, len(texts), batch)])


def build_ann_index(pool, spaces):
    ids = list(pool)
    rows_ = [pool[i] for i in ids]
    address_texts = [address_text(r['business_address']) for r in rows_]
    return AnnIndex(ids, [norm(r['country']) for r in rows_],
                    embed_in_batches(spaces.name_embed, [name_text(r['business_name']) for r in rows_]),
                    embed_in_batches(spaces.address_embed, address_texts),
                    [bool(t) for t in address_texts])


def query_ann(ann, spaces, query_rows, name_k, address_k):
    address_texts = [address_text(r['business_address']) for r in query_rows]
    return ann.search_batch(
        spaces.name_embed([name_text(r['business_name']) for r in query_rows]),
        spaces.address_embed(address_texts), [bool(t) for t in address_texts],
        [norm(r['country']) for r in query_rows], name_k, address_k, with_scores=True)
