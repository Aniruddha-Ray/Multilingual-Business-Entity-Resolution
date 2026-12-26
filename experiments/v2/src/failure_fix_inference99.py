"""Optional missing-address challenger; no labels or saved predictions required."""
import numpy as np
from ownership import winners


def route_core(core_probability, name_probability, gated_position, teachers, missing,
               full_group, countries):
    """Remove the final 50/50 blend only inside the tested missing-address route."""
    core = np.asarray(core_probability).copy()
    positions = np.asarray(gated_position)
    if positions.size == 0:
        positions = positions.astype(np.int64)
    teachers = np.asarray(teachers, np.float32)
    missing = np.asarray(missing, bool)
    groups = np.asarray(full_group)
    if teachers.shape != (len(positions), 4) or missing.shape != (len(positions),):
        raise ValueError('Gated teacher/missing-field alignment mismatch')
    if (groups.shape != core.shape or not np.issubdtype(positions.dtype, np.integer)
            or np.any(positions < 0) or np.any(positions >= len(core))
            or np.any(np.diff(positions) <= 0)):
        raise ValueError('Invalid core groups or gated positions')
    prior = .25 * teachers[:, 1] + .375 * teachers[:, 2] + .375 * teachers[:, 3]
    selected = np.flatnonzero((prior >= .05) & (prior <= .95))
    p = np.asarray(name_probability)
    if p.shape != selected.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Saved head does not match the unchanged prior gate')
    known = np.isin(np.asarray(countries)[groups[positions[selected]]], ['india', 'us'])
    mask = missing[selected] & known
    core[positions[selected[mask]]] = p[mask]
    return core


def decode(pools):
    """Frozen branch precedence and ties, rebuilt after a score changes."""
    owners = set()
    chosen = []
    address_selected = np.empty(0, int)
    for branch, (ids, group, probability, threshold) in enumerate(pools):
        ids, group, probability = map(np.asarray, (ids, group, probability))
        if not (ids.shape == group.shape == probability.shape):
            raise ValueError('Branch alignment mismatch')
        eligible = np.flatnonzero(probability >= threshold)
        eligible = eligible[np.array([str(ids[j]) not in owners for j in eligible], bool)]
        if branch == 2:
            keep = {}
            for j in eligible:
                pid = str(ids[j])
                if pid not in keep or probability[j] > probability[keep[pid]]:
                    keep[pid] = int(j)
            selected = np.array(list(keep.values()), int)
        else:
            selected = eligible[winners(ids[eligible], group[eligible], probability[eligible], threshold)]
        owners.update(map(str, ids[selected]))
        chosen.append((ids[selected], group[selected], np.full(len(selected), branch, np.uint8)))
        if branch == 3:
            address_selected = selected
    return {**{k: np.concatenate([r[i] for r in chosen]) for i, k in enumerate(
        ['selected_ids', 'selected_group', 'selected_branch'])},
        'address_selected_position': address_selected}


class MissingAddressHeadRoute:
    """Wrap the frozen three-head address predictor without changing its assets."""
    def __init__(self, base):
        self.base = base

    def predict(self, **inputs):
        result = dict(self.base.predict(**inputs))
        x = np.asarray(inputs['features272'])
        result['core_probability'] = route_core(
            result['core_probability'], result['name_probability'],
            inputs['gated_position'], inputs['teacher_probability4'],
            (x[:, 41] > 0) | (x[:, 42] > 0), inputs['full_group'],
            [r['country'] for r in inputs['reference_records']])
        pools = [
            (inputs['full_partner_ids'], inputs['full_group'], result['core_probability'], .6500000000000005),
            (inputs['novel_partner_ids'], inputs['novel_group'], result['novel_probability'], .55),
            (inputs['rescue_partner_ids'], inputs['rescue_group'], inputs['rescue_probability'], .95),
            (inputs.get('address_partner_ids', np.empty(0, str)), inputs.get('address_group', np.empty(0, int)), result['address_probability'], .55),
        ]
        result.update(decode(pools))
        return result
