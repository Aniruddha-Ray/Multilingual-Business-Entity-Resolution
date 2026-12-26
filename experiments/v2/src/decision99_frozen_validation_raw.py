"""Label-blind raw retrieval and frozen inference. Never reads a truth file."""
import os
os.environ.setdefault('ER_ALIASES','experiments/v2/artifacts/aliases_200k.json')
import argparse,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import xgboost as xgb
from fast_rich_matcher import FastRichRetriever
from reverse_fast_evidence import FastReverseEvidence,anchor_features
from graph_cross_fast_inference import expand_novel,fast_support
from graph_cross_features import cross_candidates,extend
from graph_cross_batch_inference import _ZeroProbability
from cleaning99_inference import Cleaning99Inference
from reanchor_address_inference99 import extra_features229
from reanchor_specialist471_inference99 import observable_record,add_observable_owners
ROOT=Path('experiments/v2/artifacts')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(name):
 m=xgb.XGBClassifier(n_jobs=1,device='cpu');m.load_model(ROOT/name/'validation_model.json');m.set_params(n_jobs=1,device='cpu');return m
def init():
 global R,V,S,G,C,T,RES
 R=FastRichRetriever(str(ROOT/'train_rich_alias501'));V=FastReverseEvidence(str(ROOT/'reference_train_alias501'));S=load('rich_depth8');G=load('graph_model');C=load('graph_cross_model');T=load('rich_200k_model');RES=Cleaning99Inference(R,S,C)
def teacher(x,graph=True):
 p=np.zeros((len(x),3),np.float32)
 if len(x):
  use=x[:,228]>0
  if graph and use.any():p[use,0]=G.predict_proba(x[use,:226])[:,1]
  p[:,1]=C.predict_proba(x)[:,1];p[:,2]=T.predict_proba(x[:,:192])[:,1]
 return p
def extract(r):
 assert set(r)<=set(['entity_id','name','address','country','raw_name','raw_address'])
 originals,x=R.extract(r);x=np.asarray(x,np.float32).reshape(-1,192);p=S.predict_proba(x)[:,1] if len(x) else np.empty(0,np.float32)
 candidates=[c for c,_ in originals];ids=np.array([c['entity_id'] for c in candidates]);a=anchor_features(candidates,p);rev=np.asarray([V.features(r,c,float(q)) for c,q in zip(candidates,p)],np.float32).reshape(-1,52);full=np.column_stack([x,a,rev]).astype(np.float32)
 expanded,gf=expand_novel(R,_ZeroProbability(),r,originals,x,p)
 uf,ui=extend(R,_ZeroProbability(),r,originals,gf,[c['entity_id'] for c,_ in expanded],cross_results=cross_candidates(R,r),support_fn=fast_support)
 nx=uf[len(x):].copy();ni=np.asarray(ui[len(x):],dtype=str)
 if len(nx):nx[:,192]=S.predict_proba(nx[:,:192])[:,1]
 nt=teacher(nx);rescued=RES.score(r,originals,x,p,set(ids)|set(ni));ri=np.array([z['candidate']['entity_id'] for z in rescued],dtype=str);rp=np.array([z['rescue_probability'] for z in rescued],np.float32)
 ax,ai=extra_features229(R,r,originals,x,p,set(ids)|set(ni)|set(ri));ax=np.asarray(ax,np.float32).reshape(-1,229)
 if len(ax):ax[:,192]=S.predict_proba(ax[:,:192])[:,1]
 return dict(X=full,ids=ids,nx=nx,ni=ni,nt=nt,ri=ri,rp=rp,ax=ax,ai=np.asarray(ai,dtype=str),at=teacher(ax,False))
def extract_shards(records,out,workers):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'references.json').write_text(json.dumps(records));start=time.time()
 with ProcessPoolExecutor(workers,initializer=init) as pool:
  for i,z in enumerate(pool.map(extract,records,chunksize=4)):
   np.savez_compressed(out/f'{i:05d}.npz',**z)
   if i%100==0:print(json.dumps({'stage':'raw_extract','references':i+1,'seconds':time.time()-start}),flush=True)
 (out/'extraction.json').write_text(json.dumps({'status':'COMPLETE','references':len(records),'seconds':time.time()-start,'labels_read':False}))
def combine(out):
 refs=json.loads((out/'references.json').read_text());parts={k:[] for k in ['X','ids','nx','ni','nt','ri','rp','ax','ai','at']};groups={k:[] for k in ['group','ng','rg','ag']};counts=[]
 for i in range(len(refs)):
  with np.load(out/f'{i:05d}.npz') as z:
   for k in parts:parts[k].append(z[k])
   counts.append(len(z['ids']))
   for g,k in [('group','ids'),('ng','ni'),('rg','ri'),('ag','ai')]:groups[g].append(np.full(len(z[k]),i,np.int32))
 return refs,{**{k:np.concatenate(v) for k,v in parts.items()},**{k:np.concatenate(v) for k,v in groups.items()},'counts':np.asarray(counts)}
def owners_base():
 owners={};provenance=json.loads((ROOT/'meta_residual_source300k/provenance.json').read_text())
 for i,(name,h) in enumerate(sorted(provenance['shards'].items())):
  source=ROOT/'features_gated272_additional300k'/name;tp=ROOT/'teachers_gated272_additional300k'/name
  assert sha(source)==h['features'] and sha(tp)==h['teachers']
  with np.load(source) as z:ids=z['ids'];group=z['group'];stage=z['X'][:,192];refs=[observable_record(r) for r in json.loads(str(z['meta']))]
  with np.load(tp) as z:
   np.testing.assert_array_equal(ids,z['ids']);np.testing.assert_array_equal(group,z['group']);assert str(z['source_sha256'])==h['features'];p=np.column_stack([stage,z['teacher_prob']])
  add_observable_owners(owners,ids,group,refs,p)
 with np.load(ROOT/'meta_tuning_data/gated.npz') as z:ids=z['ids'];group=z['group'];p=z['teacher_prob']
 refs=[observable_record(r) for r in json.loads((ROOT/'meta_tuning_data/tuning_entities.json').read_text())];add_observable_owners(owners,ids,group,refs,p)
 print(json.dumps({'stage':'observable_owners_rebuilt','owners':len(owners)}),flush=True);return owners

def score(out,device='cpu',add_new_owners=False,secondary=False):
 from neural_predict import NeuralPredictor
 from reverse_teacher_sidecars import Teachers
 from country_context_inference99 import CountryContextPredictor
 from decision99_unified_address_inference import UnifiedAddressMatchingPredictor
 from ensemble_predict import aligned_decision_score
 from reanchor_pilot import Reanchor
 out=Path(out);refs,d=combine(out);x=d['X'];pos=np.flatnonzero(x[:,192]>=.0001);lengths=d['counts'];gl=np.bincount(d['group'][pos],minlength=len(refs))
 teachers=Teachers(ROOT/'rich_200k_model/validation_model.json',ROOT/'reverse_200k_extended/validation_model.json',ROOT/'neural_reverse_272_f05',device=device)
 t3=teachers.predict(x[pos],gl);t4=np.column_stack([x[pos,192],t3]);rich=teachers.rich.predict_proba(x[:,:192])[:,1];old=NeuralPredictor(ROOT/'neural_attention_200k_cached',device=device,threads=2).predict_grouped(x[:,:192],lengths);reverse=load('reverse_200k_model').predict_proba(x)[:,1];rn=teachers.neural.predict_grouped(x,lengths)
 champion=np.zeros(len(x),np.float32)
 for weight,p in [(.28125,reverse),(.25,rn),(.28125,old),(.1875,rich)]:champion+=weight*p
 baseline=.5*old+.5*rich
 country=CountryContextPredictor(threads=2);head=country.predict_cached_gated(x[pos],d['ids'],lengths,pos,t4,x[:,192],champion,[r['country'] for r in refs]);owners=owners_base()
 if add_new_owners:add_observable_owners(owners,d['ids'][pos],d['group'][pos],refs,t4)
 reader=Reanchor();partners=[reader.record(str(pid)) for pid in d['ids'][pos]]
 adapter=UnifiedAddressMatchingPredictor(ROOT,ROOT/'train_rich_alias501',ROOT/'reference_train_alias501',owners,threads=2,novel_bundle='decision99_novel200k_verifier',name_bundle='joint655')
 inputs=dict(reference_records=refs,full_partner_ids=d['ids'],full_group=d['group'],country_probability=head['head'],champion_probability=champion,gated_position=pos,features272=x[pos],teacher_probability4=t4,candidate_records=partners,novel229=d['nx'],novel_teacher3=d['nt'],novel_partner_ids=d['ni'],novel_group=d['ng'],full_candidate_counts=lengths,rescue_partner_ids=d['ri'],rescue_group=d['rg'],rescue_probability=d['rp'],address229=d['ax'],address_teacher3=d['at'],address_partner_ids=d['ai'],address_group=d['ag'],unknown_country_aligned_core_probability=aligned_decision_score(head['combined'],country.threshold,.6500000000000005))
 result=adapter.predict(**inputs)
 np.savez_compressed(out/'predictions.npz',**result,ids=d['ids'],group=d['group'],novel_ids=d['ni'],novel_group=d['ng'],address_ids=d['ai'],address_group=d['ag'],baseline_probability=baseline,champion=champion,country=head['head'],teacher4=t4,gated_position=pos)
 (out/'sealed_predictions.json').write_text(json.dumps({'status':'SEALED','predictions_sha256':sha(out/'predictions.npz'),'reference_sha256':sha(out/'references.json'),'labels_read':False,'observable_owner_scope':'Verified additional300k thenfixed40062 thennewvalidation iff add_new_owners','new_owner_edges_included':add_new_owners,'baseline':'submissions/fast_neural_tree_97915480; no global ownership; threshold .6650000000000005','selected':len(result['selected_ids'])},indent=2));print(json.dumps({'stage':'predictions_sealed','selected':len(result['selected_ids'])}),flush=True)
 if secondary:
  from decision99_frozen_validation_secondary import SecondaryHead
  adapter.name=SecondaryHead(adapter.name,ROOT);secondary_result=adapter.predict(**inputs)
  np.savez_compressed(out/'secondary_predictions.npz',**secondary_result)
  (out/'sealed_secondary_predictions.json').write_text(json.dumps({'status':'SEALED','predictions_sha256':sha(out/'secondary_predictions.npz'),'reference_sha256':sha(out/'references.json'),'labels_read':False,'declaration_sha256':sha(ROOT/'decision99_frozen_validation10k/secondary_declaration.json')},indent=2));print(json.dumps({'stage':'secondary_predictions_sealed','selected':len(secondary_result['selected_ids'])}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['extract','score']);p.add_argument('--records');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--device',default='cpu');p.add_argument('--add-new-owners',action='store_true');p.add_argument('--secondary',action='store_true');a=p.parse_args()
 if a.mode=='extract':extract_shards([observable_record(r) for r in json.loads(Path(a.records).read_text())],a.out,a.workers)
 else:score(a.out,a.device,a.add_new_owners,a.secondary)
