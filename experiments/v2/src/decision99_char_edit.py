"""Fit-reference-crossfitted character noise likelihoods, appended to frozen414.

Character identities are limited to at most two codepoints per changed side;
longer spans contribute generic operation/length/context only. No address/ID
features or heldout labels fit transformation statistics.
"""
import json,time,unicodedata
from pathlib import Path
from rapidfuzz.distance import Levenshtein
import numpy as np
import decision99_name_edit as word
ROOT=word.ROOT;DATA=ROOT/'name_edit300k_data';OUT=ROOT/'decision99_char_edit'
OPS=('add','delete','substitute','repeat')
def category(s):
    if not s:return 'empty'
    return ''.join(dict.fromkeys('S' if c.isspace() else unicodedata.category(c)[0] for c in s))
def edits(left,right,channel):
    a=' '.join(unicodedata.normalize('NFC',left.casefold()).split());b=' '.join(unicodedata.normalize('NFC',right.casefold()).split());events=set();blocks=[]
    for kind,i,j,k,l in Levenshtein.opcodes(a,b):
        if kind=='equal':continue
        if blocks and blocks[-1][1]==i and blocks[-1][3]==k:
            pi,pj,pk,pl=blocks[-1];blocks[-1]=(pi,j,pk,l)
        else:blocks.append((i,j,k,l))
    for i,j,k,l in blocks:
        aa,bb=a[i:j],b[k:l];op='add' if not aa else 'delete' if not bb else 'substitute'
        position='prefix' if i==0 and k==0 else 'suffix' if j==len(a) and l==len(b) else 'middle'
        events.add((channel,op,'shape:'+str(min(len(aa),3))+':'+str(min(len(bb),3))+':'+position))
        events.add((channel,op,'category:'+category(aa)+':'+category(bb)))
        events.add((channel,op,'context:'+category(a[max(0,i-1):i])+':'+category(a[j:j+1])))
        if len(aa)<=2 and len(bb)<=2:events.add((channel,op,'chars:'+aa+' → '+bb))
        if len(aa)==len(bb)==2 and aa==bb[::-1] and aa!=bb:events.add((channel,'repeat','transpose'))
        if (not aa and bb and (a[max(0,i-len(bb)):i]==bb or a[i:i+len(bb)]==bb)) or (not bb and aa and (b[max(0,k-len(aa)):k]==aa or b[k:k+len(aa)]==aa)):events.add((channel,'repeat','repeated_char_block:'+str(min(3,max(len(aa),len(bb))))))
    # Levenshtein can represent adjacent transposition as insert/equal/delete.
    if len(a)==len(b):
        mismatch=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
        if len(mismatch)==2 and mismatch[1]==mismatch[0]+1:
            i=mismatch[0]
            if a[i:i+2]==b[i:i+2][::-1]:events.add((channel,'repeat','transpose'))
    return sorted(events)
def summarize(events,mapping):
    buckets=[[] for _ in range(10)]
    for e in events:
        value=mapping.get(e)
        if value is None:continue
        offset=0 if e[0]=='raw' else 5;buckets[offset].append(value);buckets[offset+1+OPS.index(e[1])].append(value)
    out=[]
    for v in buckets:
        if not v:out.extend([0.]*7)
        else:out.extend([sum(v),sum(v)/len(v),min(v),max(v),sum(x for x in v if x>0),sum(x for x in v if x<0),len(v)])
    return out
def main():
    word.DATA=DATA;word.OUT=OUT;word.edits=edits;word.summarize=summarize;word.main()
    with np.load(OUT/'data.npz') as z:d={k:z[k] for k in z.files}
    with np.load(ROOT/'name_edit300k/data.npz') as z:
        for key in ('y','prior','group','position','split','reference_split'):np.testing.assert_array_equal(d[key],z[key])
        d['X']=np.c_[z['X'],z['extra']]
    assert d['X'].shape[1]==414
    np.savez_compressed(OUT/'data.npz',**d)
    p=OUT/'features_report.json';r=json.loads(p.read_text());r.update(base_features=414,appended_features=70,numeric_and_address_tokens_excluded=False,name_digits_allowed=True,address_features_excluded=True,channel='Generalized character edits, short character identities, position and category context; five fitting-reference crossfolds.');p.write_text(json.dumps(r,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
