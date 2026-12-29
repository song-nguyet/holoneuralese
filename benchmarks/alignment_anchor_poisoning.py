"""Held-out cross-space alignment under poisoned/under-covered anchors.

Synthetic orthogonal ground truth allows precise attribution: target spaces
are related by one random orthogonal transform plus small isotropic noise.
Some *training correspondences* are corrupted, while test pairs remain clean.
Compare ordinary orthogonal Procrustes with iterative 25% residual trimming.
This is not a substitute for real model embeddings.
"""
import json, sys
import numpy as np

SEED=20300105; DIMS=(64,128); ANCHOR_MULT=(1,2); POISON=(0.0,0.1,0.2,0.3)
N_TEST=256; TRIALS=20; NOISE=0.03; TRIM=0.25

def normalize(x): return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-15)

def orthogonal(rng,d):
 q,r=np.linalg.qr(rng.normal(size=(d,d)))
 return q@np.diag(np.sign(np.diag(r)))

def procrustes(a,b):
 u,_,vt=np.linalg.svd(a.T@b,full_matrices=False)
 return u@vt

def trimmed(a,b):
 keep=np.ones(len(a),dtype=bool); W=procrustes(a,b)
 for _ in range(4):
  residual=1-np.sum((a@W)*b,axis=1)
  n_keep=max(a.shape[1],int(np.ceil((1-TRIM)*len(a))))
  ix=np.argpartition(residual,n_keep-1)[:n_keep]
  keep[:]=False;keep[ix]=True;W=procrustes(a[keep],b[keep])
 return W

def score(a,b,W):
 mapped=normalize(a@W); sims=mapped@b.T
 return float(np.mean(np.argmax(sims,axis=1)==np.arange(len(a)))),float(np.mean(np.sum(mapped*b,axis=1)))

def main():
 cell=0
 for d,mult,poison in ((d,m,p) for d in DIMS for m in ANCHOR_MULT for p in POISON):
  acc={"procrustes":[],"trimmed":[]}; cos={"procrustes":[],"trimmed":[]}
  for trial in range(TRIALS):
   rng=np.random.default_rng(SEED+cell*1009+trial*9176)
   Q=orthogonal(rng,d); n_anchor=d*mult
   atr=normalize(rng.normal(size=(n_anchor,d))); btr=normalize(atr@Q+NOISE*rng.normal(size=(n_anchor,d)))
   n_bad=int(round(poison*n_anchor))
   if n_bad: btr[:n_bad]=normalize(rng.normal(size=(n_bad,d)))
   ate=normalize(rng.normal(size=(N_TEST,d))); bte=normalize(ate@Q+NOISE*rng.normal(size=(N_TEST,d)))
   for name,W in (("procrustes",procrustes(atr,btr)),("trimmed",trimmed(atr,btr))):
    a,c=score(ate,bte,W);acc[name].append(a);cos[name].append(c)
  out={"kind":"cell","id":cell+1,"d":d,"anchors":n_anchor,"anchor_over_d":n_anchor/d,
       "poison_fraction":poison,"trials":TRIALS,"test_pairs_per_trial":N_TEST,"noise":NOISE,
       "trim_fraction":TRIM,"procrustes_top1":float(np.mean(acc['procrustes'])),
       "trimmed_top1":float(np.mean(acc['trimmed'])),
       "procrustes_cosine":float(np.mean(cos['procrustes'])),
       "trimmed_cosine":float(np.mean(cos['trimmed']))}
  print(json.dumps(out),flush=True);cell+=1

if __name__=="__main__":main()
