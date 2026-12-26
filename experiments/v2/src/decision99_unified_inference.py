"""Frozen strongest655/200k composition over observable candidate pools.

Retrieval, frozen272/229 features and upstream teacher scores remain separate
observable extraction stages. This adapter never accepts labels or folds.
"""
from pathlib import Path
import numpy as np
from reanchor_source_country_inference99 import SourceCountryResidualPredictor
from reanchor_specialist471_inference99 import Specialist471,observable_record
from cleaning99_rival623_inference import MissingRivalEditPredictor
from decision99_novel_predictor import NovelVerifierPredictor
from meta_features import make_features
from source_context_features import augment_source_context
from country_context_features import augment_country_context
from ensemble_predict import aligned_decision_score
from ownership import winners

class UnifiedMatchingPredictor:
    country_threshold=.6550000000000005
    core_threshold=.6500000000000005
    rescue_threshold=.95
    def __init__(self,assets,partner_index,reference_index,observable_owners,threads=2,novel_bundle='decision99_novel200k_verifier',name_bundle='joint655'):
        root=Path(assets)
        self.residual=SourceCountryResidualPredictor(root/'reanchor_source_country99',threads)
        self.specialist=Specialist471(root/'reanchor_graph99_specialist300k_471/model.json',partner_index,reference_index,observable_owners,threads)
        self.name_bundle=name_bundle
        if name_bundle=='rival623':
            self.name=MissingRivalEditPredictor(root/'name_edit300k',root/'cleaning99_country_edit',root/'decision99_char_edit',root/'cleaning99_country_char556',root/'cleaning99_rival623',partner_index,reference_index,threads)
        elif name_bundle=='joint655':
            from joint_collective655_inference import MissingCollectiveEditPredictor
            self.name=MissingCollectiveEditPredictor(root/'name_edit300k',root/'cleaning99_country_edit',root/'decision99_char_edit',root/'cleaning99_country_char556',root/'joint_collective655',partner_index,reference_index,observable_owners,threads)
        else:raise ValueError('Expected rival623 or joint655 final head')
        self.novel=NovelVerifierPredictor(root/novel_bundle,threads)
        expected={'decision99_novel100k_verifier':.8,'decision99_novel200k_verifier':.55}
        if novel_bundle not in expected or self.novel.threshold!=expected[novel_bundle]:raise ValueError('Unexpected frozen novel model/threshold composition')
    @staticmethod
    def edges(ids,group,prob,n):
        ids=np.asarray(ids,dtype=str);g=np.asarray(group);p=np.asarray(prob)
        if ids.shape!=g.shape or p.shape!=g.shape or g.ndim!=1 or not np.issubdtype(g.dtype,np.integer) or np.any(g<0) or np.any(g>=n) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):raise ValueError('Invalid observable edge arrays')
        return ids,g,p
    def predict(self,*,reference_records,full_partner_ids,full_group,country_probability,champion_probability,gated_position,features272,teacher_probability4,candidate_records,novel229,novel_teacher3,novel_partner_ids,novel_group,full_candidate_counts,rescue_partner_ids,rescue_group,rescue_probability,specialist_feature_cache=None,unknown_country_aligned_core_probability=None,collective_feature_cache=None):
        """Return complete scores and globally unique selected owners.

        Input feature pools must retain all candidate peers. country_probability
        is the standalone country346 head (including unknown-country fallback),
        champion_probability is the frozen neural/reverse/rich core. Owners passed
        to the constructor must come solely from observable confident teachers.
        Unknown countries require the upstream global fallback, already aligned
        to core_threshold, through unknown_country_aligned_core_probability.
        Optional specialist cache contains471 derived observable columns and
        local positions, never saved probabilities. When absent they are rebuilt
        using the explicit indexes. joint655 may additionally accept a full-gated
        Nx32 observable collective feature cache; raw extraction is the default.
        Rescue probabilities come from the unchanged
        Cleaning99Inference.score observable retrieval/scoring stage.
        """
        refs=[observable_record(r) for r in reference_records];n=len(refs);ids,g,head=self.edges(full_partner_ids,full_group,country_probability,n);_,_,champion=self.edges(ids,g,champion_probability,n)
        pos=np.asarray(gated_position);x=np.asarray(features272,np.float32);teachers=np.asarray(teacher_probability4,np.float32)
        if pos.ndim!=1 or not np.issubdtype(pos.dtype,np.integer) or np.any(pos<0) or np.any(pos>=len(ids)) or np.any(np.diff(pos)<=0):raise ValueError('Invalid full-pool gated positions')
        if np.any(np.diff(g)<0) or x.shape!=(len(pos),272) or teachers.shape!=(len(pos),4) or len(candidate_records)!=len(pos):raise ValueError('Grouped feature alignment invalid')
        if not np.isfinite(x).all() or not np.isfinite(teachers).all() or np.any(teachers<0) or np.any(teachers>1):raise ValueError('Invalid frozen features or teacher probabilities')
        if not np.array_equal(x[:,192],teachers[:,0]):raise ValueError('Stage1 feature/teacher mismatch')
        gg=g[pos];ii=ids[pos];lengths=np.bincount(gg,minlength=n);countries=[r['country'] for r in refs];names=[(r['raw_name'],r['name']) for r in refs];partners=[observable_record(r) if r is not None else None for r in candidate_records]
        for i,r in enumerate(partners):
            if r is not None and r['entity_id']!=ii[i]:raise ValueError('Candidate record ID mismatch')
        cn=[(r['raw_name'],r['name']) if r is not None else None for r in partners]
        x344=augment_source_context(make_features(x,teachers,lengths),ii,lengths);x346=augment_country_context(x344,countries,lengths)
        residual=self.residual.predict(x346,head[pos],names,cn,gg,countries,[v.split('-',1)[0] for v in ii]);corrected=head.copy();corrected[pos]=residual['corrected']
        core=aligned_decision_score(.25*champion+.75*corrected,self.country_threshold,self.core_threshold)
        unknown=~np.isin(np.asarray(countries)[g],['india','us'])
        if unknown.any():
            if unknown_country_aligned_core_probability is None:raise ValueError('Unknown countries require upstream global fallback already aligned to core threshold')
            _,_,fallback=self.edges(ids,g,unknown_country_aligned_core_probability,n);core[unknown]=fallback[unknown]
        if specialist_feature_cache is None:
            specialist=self.specialist.predict_gated(x,ii,lengths,teachers,refs,[r['entity_id'] for r in refs])
        else:
            sx=np.asarray(specialist_feature_cache['features'],np.float32);sp=np.asarray(specialist_feature_cache['position']);expected=np.flatnonzero((x[:,41]>0)|(x[:,42]>0))
            if not np.array_equal(sp,expected) or sx.shape!=(len(sp),471) or not np.isfinite(sx).all():raise ValueError('Derived specialist cache contract mismatch')
            specialist={'position':sp,'probability':self.specialist.model.predict_proba(sx)[:,1] if len(sx) else np.empty(0,np.float32)}
        sp=pos[specialist['position']];core[sp]=.5*core[sp]+.5*specialist['probability']
        if self.name_bundle=='joint655':
            selected,p,_,_=self.name.predict(x344,refs,partners,gg,collective_feature_cache=collective_feature_cache)
        else:
            selected,p,_,_=self.name.predict(x344,refs,partners,gg)
        np_=pos[selected];core[np_]=.5*core[np_]+.5*p
        frozen=.25*teachers[:,1]+.375*teachers[:,2]+.375*teachers[:,3]
        q,oldprior=self.novel.predict(novel229,novel_teacher3,novel_partner_ids,novel_group,countries,full_candidate_counts,gg,frozen)
        ni,ng,q=self.edges(novel_partner_ids,novel_group,q,n);ri,rg,rp=self.edges(rescue_partner_ids,rescue_group,rescue_probability,n)
        eligible=np.flatnonzero(core>=self.core_threshold);cs=eligible[winners(ids[eligible],g[eligible],core[eligible],self.core_threshold)];claimed=set(ids[cs])
        eligible=np.flatnonzero((q>=self.novel.threshold)&np.array([v not in claimed for v in ni],dtype=bool));ns=eligible[winners(ni[eligible],ng[eligible],q[eligible],self.novel.threshold)];claimed.update(ni[ns])
        # Frozen rescue ties retain the first row; core/novel exact ties reject.
        owners={}
        for j in np.flatnonzero(rp>=self.rescue_threshold):
            pid=ri[j]
            if pid not in claimed and (pid not in owners or rp[j]>rp[owners[pid]]):owners[pid]=int(j)
        rs=np.array(list(owners.values()),int)
        return {'core_probability':core,'novel_probability':q,'novel_old_prior':oldprior,'selected_ids':np.r_[ids[cs],ni[ns],ri[rs]],'selected_group':np.r_[g[cs],ng[ns],rg[rs]],'selected_branch':np.r_[np.zeros(len(cs),np.uint8),np.ones(len(ns),np.uint8),np.full(len(rs),2,np.uint8)],'residual_probability':residual['probability'],'specialist_probability':specialist['probability'],'name_probability':p}
