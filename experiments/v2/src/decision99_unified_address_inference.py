"""Observable address extension of the frozen unified composition.

This is a feature/scoring composition adapter, not a raw-TSV retriever. The
upstream address query must exclude all original, novel and rescue candidates.
"""
from pathlib import Path
import numpy as np
from decision99_unified_inference import UnifiedMatchingPredictor
from decision99_novel_predictor import NovelVerifierPredictor
from reanchor_address_inference99 import select_unclaimed

class UnifiedAddressMatchingPredictor(UnifiedMatchingPredictor):
    address_threshold=.55
    def __init__(self,assets,partner_index,reference_index,observable_owners,threads=2,novel_bundle='decision99_novel200k_verifier',name_bundle='joint655'):
        super().__init__(assets,partner_index,reference_index,observable_owners,threads,novel_bundle,name_bundle)
        # Address evidence always uses the frozen200k verifier independently of
        # any explicitly selected base novel model.
        self.address=NovelVerifierPredictor(Path(assets)/'decision99_novel200k_verifier',threads)
        if self.address.threshold!=self.address_threshold:raise ValueError('Address verifier must retain frozen .55 threshold')

    @staticmethod
    def append_address(base,ids,group,probability,prior):
        """Preserve every baseline owner; exact ties among new owners reject."""
        selected=select_unclaimed(ids,group,probability,base['selected_ids'],.55)
        result=dict(base)
        result.update(address_probability=probability,address_old_prior=prior,address_selected_position=selected)
        result['selected_ids']=np.r_[base['selected_ids'],ids[selected]]
        result['selected_group']=np.r_[base['selected_group'],group[selected]]
        result['selected_branch']=np.r_[base['selected_branch'],np.full(len(selected),3,np.uint8)]
        return result

    def predict(self,*,address229=None,address_teacher3=None,address_partner_ids=None,address_group=None,**base_inputs):
        """Return immutable base scores plus new address scores and selected owners.

        All four address inputs are optional together. Their row order is retained
        in returned probabilities. Augmented old-novel plus address competition
        context is used only for new address rows. Core context is the original
        frozen teacher mixture, never corrected champion probabilities. Inputs
        must cover complete reference pools; no labels, truth or folds are used.
        """
        supplied=[v is not None for v in (address229,address_teacher3,address_partner_ids,address_group)]
        if any(supplied) and not all(supplied):raise ValueError('Provide all four observable address arrays together')
        base=super().predict(**base_inputs)
        if not any(supplied):
            return self.append_address(base,np.empty(0,dtype=str),np.empty(0,np.int32),np.empty(0,np.float32),np.empty(0,np.float32))
        refs=base_inputs['reference_records'];n=len(refs);x=np.asarray(address229,np.float32);t=np.asarray(address_teacher3,np.float32)
        ids,g,_=self.edges(address_partner_ids,address_group,np.zeros(len(address_partner_ids)),n)
        if x.shape!=(len(ids),229) or t.shape!=(len(ids),3) or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(t<0) or np.any(t>1):raise ValueError('Invalid observable address feature/teacher alignment')
        if not len(ids):return self.append_address(base,ids,g,np.empty(0,np.float32),np.empty(0,np.float32))
        ox=np.asarray(base_inputs['novel229'],np.float32);ot=np.asarray(base_inputs['novel_teacher3'],np.float32);oi=np.asarray(base_inputs['novel_partner_ids']);og=np.asarray(base_inputs['novel_group'])
        teachers=np.asarray(base_inputs['teacher_probability4'],np.float32);cg=np.asarray(base_inputs['full_group'])[base_inputs['gated_position']];cp=.25*teachers[:,1]+.375*teachers[:,2]+.375*teachers[:,3]
        counts=np.asarray(base_inputs['full_candidate_counts']);countries=[r['country'] for r in refs]
        order=np.argsort(g,kind='stable');sg=g[order];p=np.empty(len(ids),np.float32);prior=np.empty(len(ids),np.float32)
        # Bound dense augmented context to250 complete reference pools per batch.
        for start in range(0,n,250):
            end=min(n,start+250);a,b=np.searchsorted(sg,[start,end]);positions=order[a:b]
            if not len(positions):continue
            lo,hi=np.searchsorted(og,[start,end]);cl,ch=np.searchsorted(cg,[start,end])
            xx=np.concatenate([ox[lo:hi],x[positions]]);tt=np.concatenate([ot[lo:hi],t[positions]]);ii=np.r_[oi[lo:hi],ids[positions]];gg=np.r_[og[lo:hi],g[positions]]-start
            sort=np.argsort(gg,kind='stable');extra=np.r_[np.full(hi-lo,-1,dtype=int),np.arange(len(positions))][sort]
            q,pr=self.address.predict(xx[sort],tt[sort],ii[sort],gg[sort],countries[start:end],counts[start:end],cg[cl:ch]-start,cp[cl:ch]);new=extra>=0
            p[positions[extra[new]]]=q[new];prior[positions[extra[new]]]=pr[new]
        return self.append_address(base,ids,g,p,prior)
