#!/usr/bin/env python3
"""Controlled ablation: does target-side (S2/S3-only) graph evidence on
EXISTING BM25 candidates add information beyond the leader's existing 192
features? Research/ablation only -- see `point22_target_graph.py` for the
no-leakage graph construction this script orchestrates.

Same protocol, same seed/sample/haystack as the ANN-evidence and
address/numeric experiments (`point22_eval_common.py`), so results are
directly comparable: 5-fold GroupKFold by S1 entity, out-of-fold thresholds,
exact per-entity F0.5, paired bootstrap.

Pipeline (all steps print a count so the reader can see exactly what was
built, and nothing here reads a ground-truth label except in the final
scoring step):
  1. Same haystack, same unmodified `FastRichRetriever.extract` candidates
     as every prior experiment -- candidate generation is NOT touched.
  2. Every DISTINCT candidate entity_id across all 5000 queries gets one
     BM25 self-query (itself as the query, against the SAME target index,
     self-excluded) for target-side neighbor discovery. This is the whole
     scaling argument (Section 14): bounded by retrieval fanout, not corpus
     size, using the identical mechanism already proven at production scale.
  3. Only the nodes actually needed (those candidates + their discovered
     neighbors + the 5000 S1 query names) are embedded with the Phase 3 SVD
     spaces -- not the full ~1M-row haystack pool, so this doesn't carry the
     "hold the whole corpus in memory" cost a naive design would.
  4. Edge weights = SVD name/address cosine over that bounded node set;
     `point22_target_graph.build_graph_edges` keeps the top-k per candidate.
  5. Per (query, candidate) graph features from `point22_target_graph.graph_features`.

Example:
    python point22_eval_graph_evidence.py --data ".../student_resource/dataset" \\
        --spaces experiments/v2/artifacts/point22_svd --sample-s1 5000 --distractors 1000000 --seed 31
"""
import argparse
import difflib
import json
import re
import time
from pathlib import Path

import numpy as np
import psutil
import xgboost as xgb

from common import prepare
from fast_rich_matcher import FastRichRetriever
from point22_eval_common import (
    assign_folds, bootstrap_delta, changed_entity_examples, extract_pairs, run_config,
)
from point22_haystack import build_haystack
from point22_pairwise_features import FEATURE_NAMES as PAIRWISE_NAMES
from point22_pairwise_features import pairwise_features
from point22_svd_embeddings import SVDSpaces, address_text, cosine, name_text
from point22_target_graph import GRAPH_FEATURE_NAMES, MAX_NEIGHBORS, build_graph_edges, graph_features

ASSETS = Path('experiments/v2/artifacts')
GENERIC_SUFFIX_RE = re.compile(r'\b(center|enterprises|services|ventures|partners|trading|'
                               r'corporation|solutions|group|holdings)\b', re.I)


def is_ascii(s):
    return all(ord(c) < 128 for c in s)


def char_similarity(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def categorize_name_corruption(s1_name, target_name):
    """Same heuristic used for the earlier BM25-missed-match categorization
    (Section 6 of that report), formalized here for per-pair subgroup tags.
    Labeling only -- never fed to the model."""
    if not is_ascii(target_name):
        return 'non_latin'
    if re.search(r'\.(com|co|org|net)\b', target_name, re.I) or (' ' not in target_name.strip() and len(target_name) > 8):
        return 'domain_slug'
    similarity = char_similarity(s1_name, target_name)
    if GENERIC_SUFFIX_RE.search(target_name) and similarity < 0.6:
        return 'generic_filler'
    if similarity < 0.75:
        return 'typo_scrambled'
    return 'normal'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--spaces', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=5000)
    parser.add_argument('--distractors', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--neighbors', type=int, default=MAX_NEIGHBORS)
    parser.add_argument('--work', type=Path, default=ASSETS / 'point22_phase5')
    parser.add_argument('--out', type=Path, default=ASSETS / 'point22_graph_evidence')
    args = parser.parse_args()
    process = psutil.Process()
    timing = {}
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    timing['sample_and_index_seconds'] = round(time.time() - t0, 1)
    query_ids = [i for i in truth if i in s1]
    query_rows = [s1[i] for i in query_ids]
    print(f'haystack={len(pool)} queries={len(query_ids)}', flush=True)

    retriever = FastRichRetriever(str(index_dir))
    t0 = time.time()
    blocks, y, qidx, cand_ids, cand_names = extract_pairs(retriever, query_ids, query_rows, truth)
    timing['extract_seconds'] = round(time.time() - t0, 1)
    true_counts = np.array([len(truth[qid]) for qid in query_ids], dtype=float)
    distinct_candidates = sorted(set(cand_ids))
    assert all(not eid.startswith('S1') for eid in distinct_candidates), 'S1 leaked into target node set'
    print(f'pairs={len(y)} distinct candidate nodes: {len(distinct_candidates)}', flush=True)

    # ---- Steps 2-4, chunked and memory-bounded (see the scaling note in the
    # final report: an earlier version of this script stored a full
    # (raw_name, raw_address) STRING PAIR per (candidate, hit) occurrence --
    # with ~239k candidates x up to ~90 raw BM25 hits each, that duplicated
    # text without bound and used >8.8GB and climbing after 49 minutes on
    # THIS experiment's own 1M-row haystack, well short of the ~10M-row
    # target. Fixed by caching each node's text/vectors exactly ONCE
    # (keyed by entity_id) and discarding each chunk's raw hit lists as soon
    # as that chunk's edge weights are computed, instead of accumulating a
    # global per-occurrence structure. No ground truth is read anywhere
    # below: entity_id/business_name/business_address/country only, exactly
    # like any other retrieval.
    spaces = SVDSpaces.load(args.spaces)
    name_vec, addr_vec, has_addr = {}, {}, {}

    def embed_new(items):
        """items: iterable of (entity_id, raw_name, raw_address). Embeds only
        ids not already cached; extends name_vec/addr_vec/has_addr in place."""
        new = [(i, n, a) for i, n, a in items if i not in name_vec]
        if not new:
            return
        ids = [i for i, _, _ in new]
        addrs = [address_text(a) for _, _, a in new]
        for i, v in zip(ids, spaces.name_embed([name_text(n) for _, n, _ in new])):
            name_vec[i] = v
        for i, v in zip(ids, spaces.address_embed(addrs)):
            addr_vec[i] = v
        for i, a in zip(ids, addrs):
            has_addr[i] = bool(a)

    def weight_fn(a, b):
        name_sim = cosine(name_vec[a], name_vec[b])
        if has_addr[a] and has_addr[b]:
            return (name_sim + cosine(addr_vec[a], addr_vec[b])) / 2
        return name_sim

    embed_new((eid, pool[eid]['business_name'], pool[eid]['business_address']) for eid in distinct_candidates)
    query_vec = dict(zip(query_ids, spaces.name_embed([name_text(r['business_name']) for r in query_rows])))

    CHUNK = 2000
    t0 = time.time()
    graph = {}
    neighbor_node_ids = set()
    for start in range(0, len(distinct_candidates), CHUNK):
        chunk = distinct_candidates[start:start + CHUNK]
        chunk_hits = {}  # eid -> {neighbor_id: (raw_name, raw_address)}, this chunk only
        for eid in chunk:
            row = pool[eid]
            q = {**prepare(row), 'raw_name': row['business_name'], 'raw_address': row['business_address']}
            chunk_hits[eid] = {c['entity_id']: (c['raw_name'], c['raw_address'])
                               for c, _ in retriever.retrieve(q) if c['entity_id'] != eid}
        new_nodes = {nid: raw for hits in chunk_hits.values() for nid, raw in hits.items()}
        embed_new((nid, n, a) for nid, (n, a) in new_nodes.items())
        for eid in chunk:
            graph[eid] = build_graph_edges(eid, list(chunk_hits[eid]), weight_fn, k=args.neighbors)
        neighbor_node_ids.update(new_nodes)
        if (start // CHUNK + 1) % 10 == 0 or start + CHUNK >= len(distinct_candidates):
            print(f'graph: {min(start + CHUNK, len(distinct_candidates))}/{len(distinct_candidates)} candidates, '
                  f'{len(name_vec)} nodes cached, {time.time() - t0:.0f}s', flush=True)
    timing['graph_build_seconds'] = round(time.time() - t0, 1)
    assert all(not eid.startswith('S1') for eid in neighbor_node_ids), 'S1 leaked into neighbor set'
    isolated = sum(1 for e in graph.values() if not e)
    degrees = [len(e) for e in graph.values()]
    print(f'graph: {len(graph)} candidate nodes, {isolated} isolated (no BM25 self-neighbor), '
          f'mean degree {np.mean(degrees):.2f}, {len(neighbor_node_ids)} distinct neighbor nodes, '
          f'{len(name_vec)} total nodes cached', flush=True)

    # ---- Step 5: per-(query,candidate) graph feature rows, aligned with
    # qidx/cand_ids from extract_pairs so they stack directly onto blocks['X'].
    t0 = time.time()
    graph_rows = np.empty((len(cand_ids), len(GRAPH_FEATURE_NAMES)), np.float32)
    for i, (q, eid) in enumerate(zip(qidx, cand_ids)):
        qv = query_vec[query_ids[q]]
        edges = graph.get(eid, [])
        direct_sim = cosine(qv, name_vec[eid])
        s1_sim_of = {nid: cosine(qv, name_vec[nid]) for nid, _ in edges}
        graph_rows[i] = graph_features(edges, s1_sim_of, direct_sim)
    blocks['GRAPH'] = graph_rows
    timing['graph_feature_seconds'] = round(time.time() - t0, 1)

    # ---- Subgroup tags (Section 10/13), labeling only -- never fed to the model.
    address_state = np.empty(len(cand_ids), dtype=object)
    name_category = np.empty(len(cand_ids), dtype=object)
    for i, (q, eid, name) in enumerate(zip(qidx, cand_ids, cand_names)):
        target = pool[eid]
        r = {**prepare(query_rows[q]), 'raw_name': query_rows[q]['business_name'],
             'raw_address': query_rows[q]['business_address']}
        c = {**prepare(target), 'raw_name': target['business_name'], 'raw_address': target['business_address']}
        pf = dict(zip(PAIRWISE_NAMES, pairwise_features(r, c)))
        address_state[i] = next(s for s in ('missing', 'matching', 'conflicting') if pf[f'address_state_{s}'] > 0)
        name_category[i] = categorize_name_corruption(query_rows[q]['business_name'], name)

    frozen = xgb.XGBClassifier(n_jobs=8, device='cpu')
    frozen.load_model(ASSETS / 'rich_depth8' / 'validation_model.json')
    blocks['FROZEN'] = frozen.predict_proba(blocks['X'])[:, 1:2].astype(np.float32)

    configs = {
        'A_existing192': ['X'],
        'B_+graph': ['X', 'GRAPH'],
        'S1_existing192+frozen(secondary)': ['X', 'FROZEN'],
        'S2_B+frozen(secondary)': ['X', 'GRAPH', 'FROZEN'],
    }
    folds, fold_of_query = assign_folds(query_ids, blocks['X'], y, qidx, args.folds)

    results, per_query, timing['train_seconds'] = {}, {}, {}
    for name, parts in configs.items():
        t0 = time.time()
        X = np.hstack([blocks[p] for p in parts])
        f05, oof, summary = run_config(X, y, folds, qidx, true_counts, fold_of_query)
        per_query[name] = (f05, oof)
        results[name] = summary
        timing['train_seconds'][name] = round(time.time() - t0, 1)
        print(f"{name:34} feats={summary['features']:4} F0.5={summary['macro_f05']:.5f} "
              f"P={summary['precision']:.4f} R={summary['recall']:.4f} "
              f"AP={summary['pair_average_precision']:.4f}", flush=True)

    rng = np.random.default_rng(0)
    base = per_query['A_existing192'][0]
    deltas = {name: bootstrap_delta(base, f05, rng) for name, (f05, _) in per_query.items() if name != 'A_existing192'}

    changed = changed_entity_examples(
        query_rows, query_ids, cand_ids, cand_names, qidx, truth,
        per_query['A_existing192'][0], per_query['B_+graph'][0],
        per_query['A_existing192'][1], per_query['B_+graph'][1],
        results['A_existing192']['thresholds_by_fold'], results['B_+graph']['thresholds_by_fold'], fold_of_query)

    # ---- Section 12: correlation with the strongest existing single signal
    # (the frozen score), and whether graph mainly shifts ranking or thresholding.
    frozen_flat = blocks['FROZEN'][:, 0]
    correlations = {name: round(float(np.corrcoef(graph_rows[:, i], frozen_flat)[0, 1]), 4)
                    for i, name in enumerate(GRAPH_FEATURE_NAMES)}
    thr_a = results['A_existing192']['thresholds_by_fold']
    pa = per_query['A_existing192'][1]
    borderline = np.abs(pa - np.array([thr_a[int(k)] for k in fold_of_query[qidx]])) <= 0.05
    borderline_flip = int((borderline & (np.sign(per_query['B_+graph'][1] - pa) != 0)).sum())

    # ---- Subgroup breakdown (Section 10): tag each S1 entity by its best
    # (highest name-similarity) retrieved true match, then compare F0.5.
    entity_tag = {}
    for i, (q, is_true) in enumerate(zip(qidx, y)):
        if not is_true:
            continue
        sim = char_similarity(query_rows[q]['business_name'], cand_names[i])
        prev = entity_tag.get(q)
        if prev is None or sim < prev[0]:  # keep the HARDEST true match per entity, per Section 13's focus
            entity_tag[q] = (sim, address_state[i], name_category[i])

    def subgroup_report(key_fn):
        groups = {}
        for q, tag in entity_tag.items():
            groups.setdefault(key_fn(tag), []).append(q)
        out = {}
        for key, qs in groups.items():
            idx = np.array(qs)
            out[key] = {'entities': len(qs),
                       'baseline_f05': round(float(per_query['A_existing192'][0][idx].mean()), 5),
                       'graph_f05': round(float(per_query['B_+graph'][0][idx].mean()), 5)}
            out[key]['delta'] = round(out[key]['graph_f05'] - out[key]['baseline_f05'], 5)
        return out

    subgroups = {
        'by_address_state': subgroup_report(lambda t: t[1]),
        'by_name_category': subgroup_report(lambda t: t[2]),
        'by_name_category_and_address_state': subgroup_report(lambda t: f'{t[2]}+addr_{t[1]}'),
    }
    hard_empty = [q for q, t in entity_tag.items() if t[2] != 'normal' and t[1] == 'missing']
    if hard_empty:
        idx = np.array(hard_empty)
        subgroups['hard_name_AND_empty_address'] = {
            'entities': len(hard_empty),
            'baseline_f05': round(float(per_query['A_existing192'][0][idx].mean()), 5),
            'graph_f05': round(float(per_query['B_+graph'][0][idx].mean()), 5),
        }

    # ---- Representative examples: rescue vs regression among the changed set.
    a_f, b_f = per_query['A_existing192'][0], per_query['B_+graph'][0]

    def describe(q):
        idx = np.flatnonzero(qidx == q)
        eid_of = {i: cand_ids[i] for i in idx}
        neighbors_of = {eid_of[i]: graph.get(eid_of[i], [])[:3] for i in idx}
        return {
            's1': [query_rows[q]['business_name'], query_rows[q]['business_address']],
            'candidates': [{'id': eid_of[i], 'name': cand_names[i], 'true': bool(y[i]),
                            'target_neighbors': [[n, round(float(w), 3)] for n, w in neighbors_of[eid_of[i]]]}
                           for i in idx],
            'f05_baseline': round(float(a_f[q]), 3), 'f05_graph': round(float(b_f[q]), 3),
        }

    rescues = [describe(q) for q in np.flatnonzero(b_f > a_f + 1e-9)[:5]]
    regressions = [describe(q) for q in np.flatnonzero(b_f < a_f - 1e-9)[:5]]

    report = {
        'experiment_id': 'EXP-GRAPH-EVIDENCE',
        'config': {'sample_s1': args.sample_s1, 'distractors': args.distractors, 'seed': args.seed,
                   'folds': args.folds, 'neighbors_k': args.neighbors,
                   'retriever': 'FastRichRetriever (unmodified production class)',
                   'edge_discovery': 'BM25 self-query against the same target index (O(N*k))',
                   'edge_weight': 'Phase 3 SVD name/address cosine, over BM25-narrowed candidates only'},
        'graph_feature_count': len(GRAPH_FEATURE_NAMES), 'graph_feature_names': GRAPH_FEATURE_NAMES,
        'haystack_documents': len(pool), 'queries': len(query_ids), 'pairs': int(len(y)),
        'positive_pairs': int(y.sum()), 'true_edges': int(true_counts.sum()),
        'candidate_recall_ceiling': round(float(y.sum() / true_counts.sum()), 5),
        'distinct_candidate_nodes': len(distinct_candidates), 'distinct_neighbor_nodes': len(neighbor_node_ids),
        'total_embedded_nodes': len(name_vec), 'graph_isolated_nodes': isolated,
        'graph_mean_degree': round(float(np.mean(degrees)), 3),
        'results': results, 'macro_f05_deltas_vs_A': deltas,
        'changed_entities_A_to_B': changed,
        'graph_feature_correlation_with_frozen_score': correlations,
        'borderline_cases_near_A_threshold': int(borderline.sum()),
        'borderline_cases_where_graph_flips_sign': borderline_flip,
        'subgroups': subgroups,
        'examples': {'graph_rescue': rescues, 'graph_regression': regressions},
        'timing': timing, 'rss_mb': round(process.memory_info().rss / 1e6, 1),
    }
    out = args.out / f'exp_graph_evidence_s{args.seed}_n{args.sample_s1}_d{args.distractors}.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in (
        'distinct_candidate_nodes', 'distinct_neighbor_nodes', 'total_embedded_nodes',
        'graph_isolated_nodes', 'graph_mean_degree', 'macro_f05_deltas_vs_A',
        'borderline_cases_near_A_threshold', 'borderline_cases_where_graph_flips_sign',
        'subgroups', 'timing', 'rss_mb')}, indent=2))
    print(f'changed entities A->B: improved={changed["improved"]} worsened={changed["worsened"]} '
          f'unchanged={changed["unchanged"]}')
    print(f'full report: {out}')


if __name__ == '__main__':
    main()
