"""Text-only evidence that a partner fits another reference more closely."""
import json
from functools import lru_cache
import numpy as np
import tantivy
from rich_matcher import RichRetriever
from anchor_features import support


class ReverseEvidence:
    def __init__(self, index):
        self.refs = RichRetriever(index)

    @lru_cache(maxsize=25000)
    def neighbors(self, entity_id, name, address, country):
        record = dict(entity_id=entity_id, name=name, address=address, country=country)
        found = {}
        for mode in ['combined', 'name', 'address']:
            q = self.refs.query(record, mode)
            if q is None:
                continue
            cq = tantivy.Query.term_query(self.refs.schema, 'country', country, index_option='basic')
            q = tantivy.Query.boolean_query([(tantivy.Occur.Must, q), (tantivy.Occur.Must, cq)])
            for _, addr in self.refs.searcher.search(q, limit=5, count=False).hits:
                d = self.refs.document(addr.segment_ord, addr.doc)
                key = d['entity_id'][0]
                if key not in found:
                    r = {k: d[k][0] for k in ['entity_id', 'name', 'address', 'country']}
                    r['raw_name'], r['raw_address'] = json.loads(d['raw'][0])
                    found[key] = r
        return tuple(found.values())

    def features(self, reference, candidate, probability):
        result = np.zeros(52, dtype=np.float32)
        if probability < .01:
            return result
        neighbors = self.neighbors(*(candidate[k] for k in ['entity_id', 'name', 'address', 'country']))
        evidence = np.asarray([support(c, candidate) for c in neighbors if c['entity_id'] != reference['entity_id']], dtype=np.float32)
        result[0] = 1
        if not len(evidence):
            return result
        strength = evidence[:, 0] * evidence[:, 6]
        order = np.argsort(-strength, kind='stable')
        best = evidence[order[0]]
        own = np.asarray(support(reference, candidate))
        result[1:25] = best
        result[25:49] = own - best
        result[49] = strength[order[0]]
        result[50] = strength[order[1]] if len(order) > 1 else 0
        result[51] = np.sum(strength >= own[0] * own[6])
        return result
