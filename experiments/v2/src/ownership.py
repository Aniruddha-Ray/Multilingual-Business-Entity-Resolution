"""Resolve partner ownership while preserving multiple partners per reference.

The scored-edge floor is safe only when an omitted rival cannot change the
configured log-odds margin decision. Keep original candidate lists unchanged.
"""
import numpy as np


def logit(p):
 p=np.clip(p,1e-7,1-1e-7)
 return np.log(p/(1-p))


def winners(ids,rows,prob,threshold,min_logit_gap=0.,score_floor=.01):
 ids=np.asarray(ids);rows=np.asarray(rows);prob=np.asarray(prob,dtype=np.float64)
 if not len(ids)==len(rows)==len(prob):raise ValueError('Mismatched edge arrays')
 if not (0<score_floor<threshold<1):raise ValueError('Require 0 < score floor < threshold < 1')
 if min_logit_gap<0 or logit(threshold)-logit(score_floor)<min_logit_gap:raise ValueError('Score floor could hide a decisive competitor')
 if not np.isfinite(prob).all() or np.any((prob<score_floor)|(prob>1)):raise ValueError('Invalid retained probabilities')
 if len(ids)==0:return np.array([],dtype=np.int64)
 order=np.lexsort((rows,-prob,ids));ordered_ids=ids[order]
 starts=np.r_[0,1+np.flatnonzero(ordered_ids[1:]!=ordered_ids[:-1])]
 ends=np.r_[starts[1:],len(order)];top=order[starts]
 second=np.full(len(top),score_floor,dtype=np.float64);has_rival=(ends-starts)>1
 second[has_rival]=prob[order[starts[has_rival]+1]]
 # Exact ties do not contain evidence for choosing a unique owner.
 keep=(prob[top]>=threshold)&(prob[top]>second)&(logit(prob[top])-logit(second)>=min_logit_gap)
 return top[keep]
