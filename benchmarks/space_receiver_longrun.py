"""Long paired Monte Carlo validation of the 4-sigma receiver winsorizer.

10,000 independent transmissions: 2 loads × 5 channel cases × 1,000 trials.
Each received vector is decoded raw and filtered (paired comparison). Reports
bootstrap CIs over trial-level Top-1 deltas; synthetic channel only.
"""
import json, sys
import numpy as np
sys.path.insert(0,"src")
from holoneuralese.channel_robust import winsorize_channel_impulses
from holoneuralese.unitary_hrr import bind, deterministic_role_vector, sample_unitary_codebook, unbind

SEED=20300104; D=1024; N=128; TRIALS=1000; BOOT=3000
KS=(16,48); CASES=("clean","awgn0db","impulse","burst16","burst64")

def corrupt(rng,x,case):
 y=x.copy(); rms=np.linalg.norm(x)/np.sqrt(D)
 if case=="awgn0db": y+=rng.normal(0,rms,D)
 elif case=="impulse":
  n=int(rng.integers(1,5)); ix=rng.choice(D,n,replace=False)
  y[ix]+=rng.choice([-1.,1.],n)*30*rms
 elif case.startswith("burst"):
  length=int(case[5:]); start=int(rng.integers(D-length+1))
  y[start:start+length]+=rng.choice([-1.,1.])*12*rms
 return y

def top1(y,roles,cb,ids):
 hits=0
 for j,idx in enumerate(ids): hits+=int(np.argmax(cb@unbind(roles[j],y))==idx)
 return hits/len(ids)

def main():
 _,cb=sample_unitary_codebook([f"longrun-{i}" for i in range(N)],D,SEED)
 all_summary={}
 for ki,k in enumerate(KS):
  roles=[deterministic_role_vector(f"longrun-role-{j}",D,SEED) for j in range(k)]
  for ci,case in enumerate(CASES):
   rng=np.random.default_rng(SEED+ki*1000003+ci*30011)
   raw=[]; filtered=[]; residual=[]
   for trial in range(TRIALS):
    ids=rng.choice(N,k,replace=False)
    clean=sum((bind(roles[j],cb[idx]) for j,idx in enumerate(ids)),np.zeros(D))
    damaged=corrupt(rng,clean,case)
    fixed=winsorize_channel_impulses(damaged,4.0)
    a=top1(damaged,roles,cb,ids); b=top1(fixed,roles,cb,ids)
    raw.append(a); filtered.append(b); residual.append(float(np.linalg.norm(fixed-clean)/(np.linalg.norm(clean)+1e-15)))
    print(json.dumps({"kind":"trial","K":k,"case":case,"trial":trial,"raw_top1":a,
      "clip4_top1":b,"delta":b-a,"relative_residual":residual[-1]}),flush=True)
   r=np.asarray(raw); f=np.asarray(filtered); delta=f-r; rr=np.asarray(residual)
   boot_rng=np.random.default_rng(SEED+ki*1000003+ci*30011+999)
   means=np.empty(BOOT)
   for bi in range(BOOT): means[bi]=boot_rng.choice(delta,size=TRIALS,replace=True).mean()
   row={"kind":"summary","K":k,"case":case,"trials":TRIALS,"branches":TRIALS*k,
      "raw_top1":float(r.mean()),"clip4_top1":float(f.mean()),"paired_delta":float(delta.mean()),
      "paired_delta_bootstrap95":[float(np.quantile(means,.025)),float(np.quantile(means,.975))],
      "relative_residual_mean":float(rr.mean()),"relative_residual_p95":float(np.quantile(rr,.95))}
   all_summary[f"K{k}:{case}"]=row; print(json.dumps(row),flush=True)
 print("FINAL "+json.dumps({"seed":SEED,"trials_per_cell":TRIALS,"cells":len(all_summary),"summary":all_summary}),flush=True)

if __name__=="__main__": main()
