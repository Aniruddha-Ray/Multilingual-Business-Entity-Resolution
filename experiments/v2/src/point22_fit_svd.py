#!/usr/bin/env python3
"""Fit Point 22 Phase 3 TF-IDF -> SVD spaces on a streamed, bounded sample of
the real dataset, and report timing/memory so the fit is known to be
feasible under the 16GB-RAM / limited-free-memory constraint (Section 13).

Never loads a full source TSV into memory: `common.rows` streams it row by
row, and a seeded Bernoulli filter selects an expected `sample-per-source`
rows while visiting the whole file (so the sample isn't biased toward
whichever rows happen to appear first).

Not part of the frozen pipeline's import graph; this is a one-off/diagnostic
CLI. Depends on `psutil` for the memory report only (not added to
requirements.txt -- same treatment as pytest, dev tooling only).

Example:
    python point22_fit_svd.py \\
        --data ".../student_resource/dataset" --split train \\
        --sample-per-source 150000 --out experiments/v2/artifacts/point22_svd
"""
import argparse
import json
import random
import time
from pathlib import Path

import psutil

from common import normalize_address, rows
from point22_preprocessing import alias_form, clean_address_junk
from point22_svd_embeddings import ADDRESS_NGRAM_RANGE, NAME_NGRAM_RANGE, SVDSpaces, fit_space

# Exact row counts observed on the delivered dataset (see Phase 0/3 report).
# Used only to size the streaming-sample probability; the script also works,
# with a less precisely-sized sample, on any split/count via --total-rows.
KNOWN_TRAIN_ROWS = {1: 2_206_821, 2: 5_034_616, 3: 5_285_603}


def sample_texts(data, split, source, target, seed, total_hint):
    total = total_hint or KNOWN_TRAIN_ROWS.get(source) or (target * 20)
    probability = min(1.0, target / total)
    rng = random.Random(seed + source)
    names, addresses = [], []
    for r in rows(Path(data) / split / f'{split}_source{source}.tsv'):
        if rng.random() < probability:
            names.append(alias_form(r['business_name']))
            addresses.append(normalize_address(clean_address_junk(r['business_address'])))
    return names, addresses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    parser.add_argument('--sample-per-source', type=int, default=150_000)
    parser.add_argument('--total-rows', type=int, default=0, help='Override known row count (0 = use built-in for train)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    process = psutil.Process()
    report = {'split': args.split, 'sample_per_source': args.sample_per_source,
              'rss_before_mb': process.memory_info().rss / 1e6}

    t0 = time.time()
    name_texts, address_texts = [], []
    for source in (1, 2, 3):
        n, a = sample_texts(args.data, args.split, source, args.sample_per_source, args.seed, args.total_rows)
        name_texts += n
        address_texts += a
        report[f'source{source}_sampled_rows'] = len(n)
    report['sample_seconds'] = round(time.time() - t0, 1)
    report['rss_after_sample_mb'] = round(process.memory_info().rss / 1e6, 1)

    t0 = time.time()
    name_vectorizer, name_svd = fit_space(name_texts, NAME_NGRAM_RANGE)
    report['name_fit_seconds'] = round(time.time() - t0, 1)
    report['name_vocab_size'] = len(name_vectorizer.vocabulary_)
    report['name_explained_variance'] = round(float(name_svd.explained_variance_ratio_.sum()), 4)

    t0 = time.time()
    address_vectorizer, address_svd = fit_space(address_texts, ADDRESS_NGRAM_RANGE)
    report['address_fit_seconds'] = round(time.time() - t0, 1)
    report['address_vocab_size'] = len(address_vectorizer.vocabulary_)
    report['address_explained_variance'] = round(float(address_svd.explained_variance_ratio_.sum()), 4)

    report['rss_after_fit_mb'] = round(process.memory_info().rss / 1e6, 1)

    spaces = SVDSpaces(name_vectorizer, name_svd, address_vectorizer, address_svd)
    spaces.save(args.out)
    artifact_bytes = sum(f.stat().st_size for f in Path(args.out).glob('*.joblib'))
    report['artifact_bytes'] = artifact_bytes
    (Path(args.out) / 'fit_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
