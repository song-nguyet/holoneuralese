"""Operating-envelope study for the opt-in MAD channel winsorizer.

Factorial sweep over K, burst length/amplitude and receiver threshold. Reports
Top-1 and normalized reconstruction error against the transmitted capsule.
Synthetic coordinates only; not a radiation or RF qualification.
"""
import itertools, json, sys
import numpy as np
sys.path.insert(0,"src")
from holoneuralese.channel_robust import winsorize_channel_impulses
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED=20300103; D=1024; N=128; REPEATS=30
KS=(16,48); LENGTHS=(1,16,64); AMPLITUDES=(0.0,4.0,12.0); TAUS=(None,4.0,6.0)

def main():
 _,cb=sample_unitary_codebook([f"envelope-{i}" for i in range(N)],D,SEED)
 cell=0
 for k,length,amp,tau in itertools.product(KS,LENGTHS,AMPLITUDES,TAUS):
  rng=np.random.default_rng(SEED+cell*131); cell+=1
  roles=[deterministic_role_vector(f"envelope-role-{j}",D,SEED) for j in range(k)]
  scores=[]; errors=[]
  for _ in range(REPEATS):
   ids=rng.choice(N,k,replace=False)
   clean=sum((bind(roles[j],cb[idx]) for j,idx in enumerate(ids)),np.zeros(D))
   damaged=clean.copy()
   if amp:
    start=int(rng.integers(D-length+1)); scale=np.linalg.norm(clean)/np.sqrt(D)
    damaged[start:start+length]+=rng.choice([-1.,1.])*amp*scale
   received=damaged if tau is None else winsorize_channel_impulses(damaged,tau)
   hit=0
   for j,idx in enumerate(ids): hit+=int(np.argmax(cb@unbind(roles[j],received))==idx)
   scores.append(hit/k); errors.append(np.linalg.norm(received-clean)/(np.linalg.norm(clean)+1e-15))
  a,e=np.asarray(scores),np.asarray(errors); sd=a.std(ddof=1)
  print(json.dumps({"kind":"cell","K":k,"burst_length":length,"amplitude_times_capsule_rms":amp,
    "clip_sigma":tau or "none","trials":REPEATS,"top1":float(a.mean()),
    "top1_ci95":[float(max(0,a.mean()-1.96*sd/np.sqrt(REPEATS))),float(min(1,a.mean()+1.96*sd/np.sqrt(REPEATS)))],
    "relative_error_after_filter":float(e.mean()),"relative_error_sd":float(e.std(ddof=1))}),flush=True)

if __name__=="__main__": main()
