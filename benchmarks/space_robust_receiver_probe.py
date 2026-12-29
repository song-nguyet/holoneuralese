"""Falsification probe for robust coordinate winsorization at the receiver.

Compares raw decode with MAD-calibrated clipping at 4/6/8 robust sigma for
clean, AWGN, impulse, and burst channels. No filter is recommended unless the
full measured tradeoff is acceptable. See space_channel_monte_carlo.py.
"""
import json
import sys
import numpy as np
sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED=20300102; D=1024; N=128; REPEATS=300
KS=(16,48); CHANNELS=("clean","awgn0db","cosmic_impulse","16sample_burst")
TAUS=(None,4.0,6.0,8.0)

def apply_channel(rng,x,name):
 y=x.copy(); rms=np.linalg.norm(x)/np.sqrt(D)
 if name=="awgn0db": y+=rng.normal(0,rms,D)
 elif name=="cosmic_impulse":
  ix=rng.choice(D,int(rng.integers(1,5)),replace=False); y[ix]+=rng.choice([-1.,1.],len(ix))*30*rms
 elif name=="16sample_burst":
  i=int(rng.integers(D-16)); y[i:i+16]+=rng.choice([-1.,1.])*12*rms
 return y

def winsor(x,tau):
 if tau is None: return x
 center=np.median(x); sigma=1.4826*np.median(np.abs(x-center))
 if not np.isfinite(sigma) or sigma<=1e-15: return x
 return np.clip(x,center-tau*sigma,center+tau*sigma)

def main():
 _,cb=sample_unitary_codebook([f"space-concept-{i}" for i in range(N)],D,SEED)
 for ki,k in enumerate(KS):
  roles=[deterministic_role_vector(f"robust-role-{j}",D,SEED) for j in range(k)]
  for ci,ch in enumerate(CHANNELS):
   sums={tau:[] for tau in TAUS}; rng=np.random.default_rng(SEED+ki*999+ci*101)
   for _ in range(REPEATS):
    ids=rng.choice(N,k,replace=False); x=sum((bind(roles[j],cb[idx]) for j,idx in enumerate(ids)),np.zeros(D))
    y=apply_channel(rng,x,ch)
    for tau in TAUS:
     z=winsor(y,tau); hit=0
     for j,idx in enumerate(ids): hit+=int(np.argmax(cb@unbind(roles[j],z))==idx)
     sums[tau].append(hit/k)
   for tau,vals in sums.items():
    a=np.asarray(vals); sd=a.std(ddof=1)
    print(json.dumps({"kind":"summary","K":k,"channel":ch,"clip_sigma":tau or "none",
      "trials":REPEATS,"top1":float(a.mean()),"sd":float(sd),
      "ci95":[float(max(0,a.mean()-1.96*sd/np.sqrt(REPEATS))),float(min(1,a.mean()+1.96*sd/np.sqrt(REPEATS)))]}),flush=True)

if __name__=="__main__": main()
