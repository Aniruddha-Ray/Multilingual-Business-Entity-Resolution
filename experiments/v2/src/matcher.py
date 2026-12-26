"""Local candidate retrieval and portable pairwise similarity features."""
import math
import re
from functools import lru_cache
import tantivy
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein,JaroWinkler
from build_index import open_index
from common import grams

class Retriever:
    def __init__(self,path,k=40):
        self.index=open_index(path);self.searcher=self.index.searcher();self.schema=self.index.schema;self.k=k
    @lru_cache(maxsize=50000)
    def document(self, segment, doc):
        return self.searcher.doc(tantivy.DocAddress(segment,doc)).to_dict()

    @lru_cache(maxsize=200000)
    def doc_freq(self, field, term):
        return self.searcher.doc_freq(field, term)

    def query(self, r, mode='combined'):
        Q=tantivy.Query; O=tantivy.Occur
        clauses=[]
        fields=[('name',r['name'],2.0),('address',r['address'],1.0)]
        if mode=='name':fields=[('name',r['name'],1.0)]
        if mode=='address':fields=[('address',r['address'],1.0)]
        if mode=='grams':fields=[('grams',grams(r['name']),1.0)]
        for field,value,boost in fields:
            words=sorted(set(value.split()),key=lambda w:(self.doc_freq(field,w),w))
            words=[w for w in words if self.doc_freq(field,w)>0][:{'name':4,'address':5,'grams':6}[field]]
            for word in words:
                clauses.append((O.Should,Q.boost_query(Q.term_query(self.schema,field,word,index_option='freq'),boost)))
        if not clauses:return None
        return Q.boolean_query(clauses)
    def retrieve(self,r):
        found={}
        for mode,k in [('combined',self.k),('name',20),('address',25),('grams',15)]:
            q=self.query(r,mode)
            if q is None:continue
            for rank,(score,address) in enumerate(self.searcher.search(q,limit=k,count=False).hits):
                key=(address.segment_ord,address.doc)
                if key not in found:
                    doc=self.document(address.segment_ord,address.doc)
                    if doc['country'][0]!=r['country']:continue
                    found[key]=({f:doc[f][0] for f in ['entity_id','name','address','country']},[0.,0.,0.,0.])
                found[key][1][['combined','name','address','grams'].index(mode)]=1/(rank+1)
        return sorted(found.values(),key=lambda z:z[0]['entity_id'])

@lru_cache(maxsize=100000)
def attributes(name,address):
    nt=set(name.split());at=set(address.split())
    numbers=set(re.findall(r'\d+',address))
    postal={n for n in numbers if len(n)>=5}
    firstnum=re.search(r'\d+',address)
    initials=''.join(w[0] for w in name.split() if w)
    return nt,at,numbers,postal,firstnum.group() if firstnum else '',initials,grams(name).split()

def overlaps(a,b):
    inter=len(a&b)
    return [inter/max(1,len(a|b)),inter/max(1,len(a)),inter/max(1,len(b)),float(bool(a) and a==b)]

def features(a,b,ranks):
    n,m=a['name'],b['name'];x,y=a['address'],b['address']
    an,aa,anum,ap,af,ai,ag=attributes(n,x)
    bn,ba,bnum,bp,bf,bi,bg=attributes(m,y)
    out=[]
    for s,t in [(n,m),(x,y)]:
        out += [fuzz.ratio(s,t)/100,fuzz.token_sort_ratio(s,t)/100,
                fuzz.token_set_ratio(s,t)/100,fuzz.partial_ratio(s,t)/100,
                Levenshtein.normalized_similarity(s,t),JaroWinkler.normalized_similarity(s,t),
                min(len(s),len(t))/max(1,len(s),len(t)),float(bool(s) and s==t)]
    out+=overlaps(an,bn)+overlaps(aa,ba)+overlaps(anum,bnum)+overlaps(ap,bp)+overlaps(set(ag),set(bg))
    out+=[float(bool(af) and af==bf),float(bool(anum) and bool(bnum) and not anum&bnum),
          float(bool(ap) and bool(bp) and not ap&bp),float(bool(ai) and ai==bi),
          fuzz.ratio(ai,bi)/100,float(not x),float(not y),len(an),len(bn),len(aa),len(ba)]
    # Best token alignment handles abbreviation/typo mixtures and word reordering.
    for s,t in [(an,bn),(bn,an),(aa,ba),(ba,aa)]:
        sim=[max((fuzz.ratio(w,v)/100 for v in t),default=0) for w in s]
        out += [sum(sim)/max(1,len(sim)),min(sim,default=0)]
    out+=ranks
    return out
