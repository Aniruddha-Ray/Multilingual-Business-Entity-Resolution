"""Label-blind rescue retrieval and representative, tuning-only recall probe.

No learned dictionaries or truth-dependent queries. The sampling hash is fixed
before evaluating labels. Candidate oracle is explicitly not classifier accuracy.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import tantivy
from common import f05
from fast_rich_matcher import FastRichRetriever

ROOT = Path('experiments/v2/artifacts')
R = None


def init(index):
    global R
    R = FastRichRetriever(index)


def rescue_candidates(retriever, record, limit=40):
    """Return independent retrieval pools; preserves index-normalized text."""
    q, o = tantivy.Query, tantivy.Occur
    words = sorted(set(record['name'].split()),
                   key=lambda w: (retriever.doc_freq('name', w), w))
    words = [w for w in words if w not in {'and', 'the', 'of', 'com', 'www'}][:5]
    if not words:
        return {key: [] for key in ['conjunction', 'fuzzy_conjunction', 'joined']}
    country = (o.Must, q.term_query(retriever.schema, 'country', record['country'], index_option='basic'))
    queries = {}
    queries['conjunction'] = q.boolean_query([country] + [
        (o.Must, q.term_query(retriever.schema, 'name', w, index_option='freq')) for w in words])
    queries['fuzzy_conjunction'] = q.boolean_query([country] + [
        (o.Must, q.fuzzy_term_query(retriever.schema, 'name', w, distance=1, transposition_cost_one=True))
        if len(w) >= 4 else (o.Must, q.term_query(retriever.schema, 'name', w, index_option='freq'))
        for w in words[:4]])
    ordered = [w for w in record['name'].split() if w not in {'and', 'the', 'of', 'com', 'www'}]
    compact = ''.join(ordered)
    if len(ordered) >= 2 and len(compact) >= 6:
        queries['joined'] = q.boolean_query([country, (o.Must,
            q.fuzzy_term_query(retriever.schema, 'name', compact, distance=1, transposition_cost_one=True))])
    result = {key: [] for key in ['conjunction', 'fuzzy_conjunction', 'joined']}
    for mode, query in queries.items():
        for rank, (_, doc) in enumerate(retriever.searcher.search(query, limit=limit, count=False).hits):
            d = retriever.document(doc.segment_ord, doc.doc)
            candidate = {key: d[key][0] for key in ['entity_id', 'name', 'address', 'country']}
            candidate['raw_name'], candidate['raw_address'] = json.loads(d['raw'][0])
            result[mode].append((candidate, 1 / (rank + 1)))
    return result


def probe(job):
    record, baseline = job
    truth = set(record['truth'])
    baseline = set(baseline)
    start = time.perf_counter()
    pools = rescue_candidates(R, record)
    pools = {key: {c['entity_id'] for c, _ in candidates} for key, candidates in pools.items()}
    pools['union'] = set().union(*pools.values())
    return {'reference_id': record['entity_id'], 'country': record['country'],
            'truth': len(truth), 'base_found': len(truth & baseline),
            'base_oracle': f05(truth, truth & baseline), 'seconds': time.perf_counter() - start,
            'modes': {key: {'extra_pairs': len(pool - baseline),
                            'extra_true': len((pool - baseline) & truth),
                            'new_oracle': f05(truth, truth & (baseline | pool)),
                            'extra_true_ids': sorted((pool - baseline) & truth)}
                      for key, pool in pools.items()}}


def main(args):
    meta = json.loads((ROOT/'meta_expert_combined122k/tuning_entities.json').read_text())
    selected = sorted(meta, key=lambda r: hashlib.sha256(('cleaning99-v1:' + r['entity_id']).encode()).digest())[:args.references]
    target = {r['entity_id']: set() for r in selected}
    for pred, metapath in [('meta_expert_combined122k/blend_predictions.npz', 'meta_expert_combined122k/tuning_entities.json'),
                           ('graph_cross_neural_reverse_f05_overlay.npz', 'graph_cross_neural_reverse_f05_overlay.entities.json')]:
        records = json.loads((ROOT/metapath).read_text())
        wanted = {i: r['entity_id'] for i, r in enumerate(records) if r['entity_id'] in target}
        with np.load(ROOT/pred) as z:
            groups, ids = z['group'], z['ids']
            mask = np.isin(groups, list(wanted))
            for group, entity in zip(groups[mask], ids[mask]):
                target[wanted[int(group)]].add(str(entity))
    start = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init,
                             initargs=(str(ROOT/'train_rich_alias501'),)) as pool:
        for row in pool.map(probe, [(r, target[r['entity_id']]) for r in selected], chunksize=4):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(json.dumps({'references': len(rows), 'seconds': time.time()-start}), flush=True)
    base = float(np.mean([r['base_oracle'] for r in rows]))
    truth = sum(r['truth'] for r in rows)
    found = sum(r['base_found'] for r in rows)
    report = {'status': 'representative_tuning_retrieval_probe_only', 'fresh_audit_evaluated': False,
              'sampling': 'lowest SHA256(cleaning99-v1:reference_id), independent of labels',
              'references': len(rows), 'seconds': time.time()-start, 'workers': args.workers,
              'baseline_candidate_recall': found/truth, 'baseline_oracle_macro_f05': base,
              'oracle_is_not_achieved_model_score': True,
              'modes': {key: {'extra_true': sum(r['modes'][key]['extra_true'] for r in rows),
                               'mean_extra_pairs': float(np.mean([r['modes'][key]['extra_pairs'] for r in rows])),
                               'candidate_recall': (found + sum(r['modes'][key]['extra_true'] for r in rows))/truth,
                               'oracle_macro_f05': float(np.mean([r['modes'][key]['new_oracle'] for r in rows])),
                               'oracle_lift': float(np.mean([r['modes'][key]['new_oracle'] for r in rows]))-base}
                        for key in rows[0]['modes']}}
    (ROOT/args.output).write_text(json.dumps({'summary': report, 'references': rows}, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--references', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', default='cleaning99_retrieval_probe.json')
    main(parser.parse_args())
