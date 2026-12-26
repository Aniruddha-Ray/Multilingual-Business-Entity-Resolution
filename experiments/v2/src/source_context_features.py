"""Competition within each record source, using only the S2/S3 prefix.

Numeric entity IDs are never features. Multiple matches from one source remain
permitted: these are learned evidence features, not an exclusivity constraint.
"""
import numpy as np


def augment_source_context(x, ids, lengths):
    x=np.asarray(x,dtype=np.float32);ids=np.asarray(ids,dtype=str)
    lengths=np.asarray(lengths,dtype=np.int64)
    assert x.shape==(len(ids),316) and lengths.sum()==len(ids)
    source=np.where(np.char.startswith(ids,'S2-'),0,np.where(np.char.startswith(ids,'S3-'),1,2))
    extra=np.zeros((len(x),28),dtype=np.float32)
    extra[np.arange(len(x)),source]=1
    offset=0
    for length in lengths:
        for s in range(3):
            indices=offset+np.flatnonzero(source[offset:offset+length]==s)
            if not len(indices):continue
            p=x[indices,272:276];ordered=np.sort(p,axis=0)
            top=ordered[-1];runner=ordered[-2] if len(indices)>1 else np.zeros(4,dtype=np.float32)
            extra[indices,3]=len(indices)
            extra[indices,4:8]=top;extra[indices,8:12]=runner
            extra[indices,12:16]=p.sum(0);extra[indices,16:20]=p.mean(0)
            extra[indices,20:24]=p-top
            for j in range(4):extra[indices,24+j]=np.searchsorted(ordered[:,j],p[:,j],side='right')/len(indices)
        offset+=length
    return np.concatenate([x,extra],axis=1)
