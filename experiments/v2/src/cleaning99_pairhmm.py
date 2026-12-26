"""Proper joint pair-HMM likelihoods with M/I/D emissions and explicit end."""
import math,unicodedata
import numpy as np
from numba import njit,prange
@njit(cache=True)
def lse(a,b,c):
 m=max(a,b,c)
 if m<-1e290:return -1e300
 return m+math.log(math.exp(a-m)+math.exp(b-m)+math.exp(c-m))
@njit(cache=True)
def ladd(a,b):
 m=max(a,b)
 if m<-1e290:return -1e300
 return m+math.log(math.exp(a-m)+math.exp(b-m))
@njit(cache=True)
def alignment(a,b,start,trans,match,insert,delete):
 n=len(a);m=len(b)
 if n==0 and m==0:return start[3],start[3]
 f=np.full((n+1,m+1,3),-1e300);v=np.full((n+1,m+1,3),-1e300)
 for i in range(n+1):
  for j in range(m+1):
   if i>0 and j>0:
    ff=lse(f[i-1,j-1,0]+trans[0,0],f[i-1,j-1,1]+trans[1,0],f[i-1,j-1,2]+trans[2,0]);vv=max(v[i-1,j-1,0]+trans[0,0],v[i-1,j-1,1]+trans[1,0],v[i-1,j-1,2]+trans[2,0])
    if i==1 and j==1:ff=ladd(ff,start[0]);vv=max(vv,start[0])
    f[i,j,0]=ff+match[a[i-1],b[j-1]];v[i,j,0]=vv+match[a[i-1],b[j-1]]
   if j>0:
    ff=lse(f[i,j-1,0]+trans[0,1],f[i,j-1,1]+trans[1,1],f[i,j-1,2]+trans[2,1]);vv=max(v[i,j-1,0]+trans[0,1],v[i,j-1,1]+trans[1,1],v[i,j-1,2]+trans[2,1])
    if i==0 and j==1:ff=ladd(ff,start[1]);vv=max(vv,start[1])
    f[i,j,1]=ff+insert[b[j-1]];v[i,j,1]=vv+insert[b[j-1]]
   if i>0:
    ff=lse(f[i-1,j,0]+trans[0,2],f[i-1,j,1]+trans[1,2],f[i-1,j,2]+trans[2,2]);vv=max(v[i-1,j,0]+trans[0,2],v[i-1,j,1]+trans[1,2],v[i-1,j,2]+trans[2,2])
    if i==1 and j==0:ff=ladd(ff,start[2]);vv=max(vv,start[2])
    f[i,j,2]=ff+delete[a[i-1]];v[i,j,2]=vv+delete[a[i-1]]
 return lse(f[n,m,0]+trans[0,3],f[n,m,1]+trans[1,3],f[n,m,2]+trans[2,3]),max(v[n,m,0]+trans[0,3],v[n,m,1]+trans[1,3],v[n,m,2]+trans[2,3])
@njit(cache=True,parallel=True)
def features(left,right,lengths,model_index,start,trans,match,insert,delete,source,target):
 result=np.empty((len(left),24),np.float32)
 for row in prange(len(left)):
  fold=model_index[row]
  for channel in range(2):
   a=left[row,channel,:lengths[row,channel,0]];b=right[row,channel,:lengths[row,channel,1]];length=max(1,len(a)+len(b));f=np.zeros(2);v=np.zeros(2);ind=np.zeros(2);copy=np.zeros(2)
   for label in range(2):
    f[label],v[label]=alignment(a,b,start[fold,channel,label],trans[fold,channel,label],match[fold,channel,label],insert[fold,channel,label],delete[fold,channel,label])
    for c in a:ind[label]+=source[fold,channel,label,c]
    for c in b:ind[label]+=target[fold,channel,label,c]
    if len(a):
     copy[label]=start[fold,channel,label,0]+trans[fold,channel,label,0,3]+(len(a)-1)*trans[fold,channel,label,0,0]
     for c in a:copy[label]+=match[fold,channel,label,c,c]
    else:copy[label]=start[fold,channel,label,3]
   same=len(a)==len(b)
   if same:
    for j in range(len(a)):
     if a[j]!=b[j]:same=False
   result[row,channel*12:(channel+1)*12]=np.array([f[0]/length,f[1]/length,(f[0]-f[1])/length,v[0]/length,v[1]/length,(v[0]-v[1])/length,(f[0]-v[0])/length,(f[1]-v[1])/length,(f[0]-ind[0])/length,(f[1]-ind[1])/length,(f[0]-f[1]-copy[0]+copy[1])/length,(1.0 if same else 0.0)],np.float32)
 return result
def normalize(raw):
 s=unicodedata.normalize('NFC',raw)
 return s if len(s)<=96 else s[:48]+s[-48:]
def symbol(c,vocabulary):return vocabulary.get(c,vocabulary['<'+unicodedata.category(c)[0]+'>'])
def encode_pairs(pairs,vocabulary):
 left=np.zeros((len(pairs),2,96),np.int32);right=np.zeros_like(left);lengths=np.zeros((len(pairs),2,2),np.int32)
 for i,pair in enumerate(pairs):
  for ch,(a,b) in enumerate(pair):
   left[i,ch,:len(a)]=[symbol(c,vocabulary) for c in a];right[i,ch,:len(b)]=[symbol(c,vocabulary) for c in b];lengths[i,ch]=[len(a),len(b)]
 return left,right,lengths
def checks(models):
 a=np.array([0],np.int32);empty=np.empty(0,np.int32);s,t,m,i,d=[models[k][5,0,0] for k in ('start','trans','match','insert','delete')]
 for aa,bb in [(empty,empty),(a,empty),(empty,a),(a,a),(np.array([0,1],np.int32),np.array([1,0],np.int32))]:
  f,v=alignment(aa,bb,s,t,m,i,d);assert np.isfinite(f) and f>=v-1e-10
 assert alignment(empty,empty,s,t,m,i,d)==(s[3],s[3]);np.testing.assert_allclose(alignment(a,empty,s,t,m,i,d),[s[2]+d[0]+t[2,3]]*2,rtol=0,atol=1e-12);np.testing.assert_allclose(alignment(empty,a,s,t,m,i,d),[s[1]+i[0]+t[1,3]]*2,rtol=0,atol=1e-12)
 paths=np.array([s[0]+m[0,0]+t[0,3],s[1]+i[0]+t[1,2]+d[0]+t[2,3],s[2]+d[0]+t[2,1]+i[0]+t[1,3]]);f,v=alignment(a,a,s,t,m,i,d);np.testing.assert_allclose([f,v],[np.logaddexp.reduce(paths),paths.max()],rtol=0,atol=1e-12)

def feature_matrix(pairs,model_index,models,vocabulary):
 left,right,lengths=encode_pairs(pairs,vocabulary);result=features(left,right,lengths,model_index,**models)
 for channel in range(2):result[:,channel*12+11]=np.array([a==b for pair in pairs for a,b in [pair[channel]]],np.float32)
 assert np.isfinite(result).all() and (result[:,[6,7,18,19]]>=-1e-7).all()
 return result
