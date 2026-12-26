"""Frozen name-edit head: inputs contain observable features and names only."""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from decision99_name_edit import edits, summarize


class NameEditPredictor:
    def __init__(self, assets, threads=2):
        assets = Path(assets)
        self.mapping = {
            tuple(row['event']): row['log_odds']
            for row in json.loads((assets / 'edit_map.json').read_text())['events']
        }
        self.threads = threads
        self.model = xgb.Booster(params={'nthread': threads})
        self.model.load_model(assets / 'name_edit414.json')
        if self.model.num_features() != 414:
            raise ValueError('Expected the frozen 414-feature name-edit model')

    def predict(self, features344, reference_names, candidate_names, group):
        """Return selected row indices, probabilities, and 70 name-edit features.

        Names are pairs (raw_name, normalized_name). Group maps each candidate
        row to its reference. Truth, folds, and labels are not accepted inputs.
        """
        x = np.asarray(features344, dtype=np.float32)
        group = np.asarray(group)
        if x.ndim != 2 or x.shape[1] != 344 or not np.isfinite(x).all():
            raise ValueError('Expected finite 344-column source-context features')
        if (len(candidate_names) != len(x) or group.shape != (len(x),)
                or not np.issubdtype(group.dtype, np.integer)
                or np.any(group < 0) or np.any(group >= len(reference_names))):
            raise ValueError('Candidate/reference alignment is invalid')
        prior = .25 * x[:, 273] + .375 * x[:, 274] + .375 * x[:, 275]
        if np.any(prior < 0) or np.any(prior > 1):
            raise ValueError('Teacher probabilities must lie in [0, 1]')
        selected = np.flatnonzero((prior >= .05) & (prior <= .95))
        extra = []
        for j in selected:
            raw_a, norm_a = reference_names[int(group[j])]
            raw_b, norm_b = candidate_names[j]
            extra.append(summarize(
                edits(raw_a, raw_b, 'raw') + edits(norm_a, norm_b, 'normalized'),
                self.mapping,
            ))
        extra = np.asarray(extra, dtype=np.float32).reshape((-1, 70))
        if not len(selected):
            return selected, np.empty(0, dtype=np.float32), extra
        p = np.clip(prior[selected], 1e-6, 1-1e-6)
        matrix = xgb.DMatrix(
            np.c_[x[selected], extra], base_margin=np.log(p / (1-p)),
            nthread=self.threads,
        )
        return selected, self.model.predict(matrix), extra
