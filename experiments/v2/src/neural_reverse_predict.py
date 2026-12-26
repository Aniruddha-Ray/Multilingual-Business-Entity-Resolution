"""Portable272-feature gated neural inference; outside-gate prior is unchanged."""
import json
from pathlib import Path
import numpy as np
import torch
from neural_reverse_network import ReverseSetNetwork


class ReverseNeuralPredictor:
    def __init__(self,bundle_path,device='cpu',batch_size=64,threads=1):
        bundle=Path(bundle_path);report=json.loads((bundle/'report.json').read_text());config=report['config']
        self.device=torch.device(device)
        if self.device.type=='cpu':torch.set_num_threads(threads)
        self.model=ReverseSetNetwork(config['width'],config['residual']).to(self.device)
        self.model.load_state_dict(torch.load(bundle/'model.pt',map_location=self.device,weights_only=True));self.model.eval()
        with np.load(bundle/'normalization.npz') as z:self.mean,self.scale=z['mean'].copy(),z['scale'].copy()
        if self.mean.shape!=(272,) or self.scale.shape!=(272,) or not (self.scale>0).all():raise ValueError('Invalid normalization')
        self.gate=float(config['gate']);self.threshold=float(report['threshold']);self.batch_size=int(batch_size)
        if self.batch_size<1:raise ValueError('Invalid batch size')

    @classmethod
    def load(cls,bundle_path,device='cpu',**kwargs):return cls(bundle_path,device,**kwargs)

    def predict_grouped(self,X,lengths):
        X=np.asarray(X,dtype=np.float32);lengths=np.asarray(lengths)
        if lengths.size==0:lengths=lengths.astype('int64')
        if X.ndim!=2 or X.shape[1]!=272 or not np.isfinite(X).all():raise ValueError('Expected finite N x272 features')
        if lengths.ndim!=1 or not np.issubdtype(lengths.dtype,np.integer) or (lengths<0).any() or int(lengths.sum())!=len(X):raise ValueError('Invalid group lengths')
        prior=X[:,192].copy()
        if ((prior<0)|(prior>1)).any():raise ValueError('Feature192 must be a probability')
        gate=prior>=self.gate
        if not gate.any():return prior
        group=np.repeat(np.arange(len(lengths)),lengths);counts=np.bincount(group[gate],minlength=len(lengths));offsets=np.r_[0,np.cumsum(counts)]
        selected=X[gate];selected_prior=prior[gate];probabilities=[]
        with torch.inference_mode():
            for start in range(0,len(counts),self.batch_size):
                stop=min(start+self.batch_size,len(counts));current=counts[start:stop];size=max(1,int(current.max(initial=0)))
                valid=np.arange(size)[None,:]<current[:,None];indices=np.where(valid,offsets[start:stop,None]+np.arange(size)[None,:],0)
                features=selected[indices];features=np.clip((np.sign(features)*np.log1p(np.abs(features))-self.mean)/self.scale,-10.,10.)
                fx=torch.as_tensor(features,device=self.device);vp=torch.as_tensor(selected_prior[indices],device=self.device);mask=torch.as_tensor(valid,device=self.device)
                probabilities.append(torch.sigmoid(self.model(fx,mask,vp))[mask].cpu().numpy())
        prior[gate]=np.concatenate(probabilities)
        return prior


def load(bundle_path,device='cpu',**kwargs):return ReverseNeuralPredictor.load(bundle_path,device,**kwargs)
