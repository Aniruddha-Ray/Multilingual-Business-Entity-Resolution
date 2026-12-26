"""Portable source/country strong-margin residual; no labels or numeric IDs.

Unknown countries retain the upstream global-fallback probability unchanged.
Feature extraction nevertheless defines all source/country map fallbacks.
"""
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from decision99_name_edit import edits,summarize

class SourceCountryResidualPredictor:
    def __init__(self,assets,threads=2):
        assets=Path(assets);self.threads=threads;payload=json.loads((assets/'maps.json').read_text())
        if payload['minimum_distinct_reference_support']!=8:raise ValueError('Unexpected map support rule')
        self.maps={key:{tuple(r['event']):float(r['log_odds']) for r in rows} for key,rows in payload['contexts'].items()}
        required={'global','india','us','S2','S3','india:S2','india:S3','us:S2','us:S3'}
        if set(self.maps)!=required:raise ValueError('Map context manifest mismatch')
        self.cache={};self.model=xgb.Booster();self.model.load_model(assets/'source_country486.json');self.model.set_param({'device':'cpu','nthread':threads})
        if self.model.num_features()!=486:raise ValueError('Expected486-feature checkpoint')
    def conditional_map(self,country,source):
        # Unknown categorical values have explicit pooled fallbacks; no ID parsing.
        country=country if country in ['india','us'] else 'unknown';source=source if source in ['S2','S3'] else 'unknown';key=(country,source)
        if key not in self.cache:
            mapping=self.maps['global'].copy()
            if country!='unknown':mapping.update(self.maps[country])
            if source!='unknown':mapping.update(self.maps[source])
            if country!='unknown' and source!='unknown':mapping.update(self.maps[country+':'+source])
            self.cache[key]=mapping
        return self.cache[key]
    def name_features(self,reference_name,candidate_name,country,source):
        raw_a,norm_a=reference_name;raw_b,norm_b=candidate_name
        events=edits(raw_a,raw_b,'raw')+edits(norm_a,norm_b,'normalized')
        return np.asarray(summarize(events,self.maps['global'])+summarize(events,self.conditional_map(country,source)),np.float32)
    def predict(self,features346,strong_prior,reference_names,candidate_names,group,reference_countries,candidate_sources):
        x=np.asarray(features346,dtype=np.float32);prior=np.asarray(strong_prior);g=np.asarray(group);sources=np.asarray(candidate_sources,dtype=str)
        if x.ndim!=2 or x.shape[1]!=346 or not np.isfinite(x).all():raise ValueError('Expected finite Nx346 country features')
        if prior.shape!=(len(x),) or not np.issubdtype(prior.dtype,np.floating) or not np.isfinite(prior).all() or ((prior<0)|(prior>1)).any():raise ValueError('Invalid strong probabilities')
        if len(candidate_names)!=len(x) or len(reference_countries)!=len(reference_names) or g.shape!=(len(x),) or not np.issubdtype(g.dtype,np.integer) or (g<0).any() or (g>=len(reference_names)).any() or sources.shape!=(len(x),):raise ValueError('Candidate/reference/source alignment is invalid')
        countries=np.asarray(reference_countries,dtype=str)[g];flags=np.c_[countries=='india',countries=='us'].astype(np.float32)
        if not np.array_equal(x[:,344:346],flags):raise ValueError('Country flags disagree with reference countries')
        known=np.isin(countries,['india','us']);selected=np.flatnonzero((prior>.01)&(prior<.99)&known)
        extra=np.asarray([self.name_features(reference_names[int(g[i])],candidate_names[i],countries[i],sources[i]) for i in selected],np.float32).reshape(-1,140);corrected=prior.copy()
        if len(selected):
            p=np.clip(prior[selected],1e-6,1-1e-6);corrected[selected]=self.model.predict(xgb.DMatrix(np.c_[x[selected],extra],base_margin=np.log(p/(1-p)),nthread=self.threads))
        return {'selected':selected,'extra':extra,'probability':corrected[selected],'corrected':corrected,'bypassed_unknown_country':~known}
