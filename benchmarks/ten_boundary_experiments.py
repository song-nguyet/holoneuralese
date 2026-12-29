"""Ten distinct protocol/decoder boundary experiments (synthetic, seeded).

Each probe isolates one failure mode or numerical property. These are tests of
the vector algebra/protocol boundary, not evidence of natural-language utility.
Run: PYTHONPATH=src python benchmarks/ten_boundary_experiments.py
"""
import json, sys
import numpy as np
sys.path.insert(0,"src")
from holoneuralese.unitary_hrr import (bind, deterministic_role_vector,
 resonator_factorize_3way_checked, sample_unitary_codebook, unbind)

SEED=20300107; D=512; N=256; REPS=100

def retrieve(x,role,cb,target):
 sims=cb@unbind(role,x); return int(np.argmax(sims))==int(target)

def emit(name, rows):
 for r in rows: print(json.dumps({"kind":"trial","experiment":name,**r}),flush=True)
 a=[r.get("score",0.) for r in rows]
 print(json.dumps({"kind":"summary","experiment":name,"n":len(rows),
                   "mean_score":float(np.mean(a)) if a else None,
                   "extras":rows[0].get("extra",{}) if rows else {}}),flush=True)

def main():
 root=np.random.default_rng(SEED); names=[f"boundary-{i}" for i in range(1024)]
 _,cb=sample_unitary_codebook(names,D,SEED)
 # 1: branch amplitude imbalance
 for amp in (.125,.25,.5,1.,2.):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+1000+t); chosen=rng.choice(1024,16,False)
   roles=[deterministic_role_vector(f"w-{j}",D,SEED) for j in range(16)]
   x=sum((bind(roles[j],cb[idx])*(amp if j==0 else 1.) for j,idx in enumerate(chosen)),np.zeros(D))
   rows.append({"trial":t,"score":float(retrieve(x,roles[0],cb,chosen[0])),"extra":{"amplitude":amp}})
  emit("01_weight_imbalance",rows)
 # 2: retrieval candidate-set size
 for n in (32,64,128,256,512,1024):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+2000+t); chosen=rng.choice(n,16,False)
   roles=[deterministic_role_vector(f"n-{j}",D,SEED) for j in range(16)]
   x=sum((bind(roles[j],cb[idx]) for j,idx in enumerate(chosen)),np.zeros(D))
   rows.append({"trial":t,"score":float(retrieve(x,roles[0],cb[:n],chosen[0])),"extra":{"candidates":n}})
  emit("02_candidate_set_size",rows)
 # 3: one near-duplicate candidate
 for sim in (.90,.95,.99,.999):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+3000+t); chosen=rng.choice(N,16,False); target=cb[chosen[0]]
   noise=rng.normal(size=D);noise-=noise@target*target;noise/=np.linalg.norm(noise)
   near=sim*target+np.sqrt(1-sim*sim)*noise
   other=[q for q in range(N) if q!=chosen[0]][:N-2]
   candidates=np.vstack((target,near,cb[other]))
   role=deterministic_role_vector("near-role",D,SEED)
   x=bind(role,target)+sum((bind(deterministic_role_vector(f"near-bg-{j}",D,SEED),cb[idx]) for j,idx in enumerate(chosen[1:])),np.zeros(D))
   rows.append({"trial":t,"score":float(retrieve(x,role,candidates,0)),"extra":{"target_near_cosine":sim}})
  emit("03_near_duplicate_candidates",rows)
 # 4: namespace mismatch
 rows=[]
 for t in range(REPS):
  rng=np.random.default_rng(SEED+4000+t); idx=int(rng.integers(N)); value=cb[idx]
  right=deterministic_role_vector("shared-role",D,111); wrong=deterministic_role_vector("shared-role",D,222)
  x=bind(right,value)
  rows.append({"trial":t,"score":float(retrieve(x,right,cb[:N],idx)),"extra":{"wrong_namespace_retrieves":retrieve(x,wrong,cb[:N],idx)}})
 emit("04_namespace_mismatch",rows)
 # 5: same role used for two independent values
 for ratio in (.25,.5,1.,2.,4.):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+5000+t); i,j=rng.choice(N,2,False); role=deterministic_role_vector("collision",D,SEED)
   x=bind(role,cb[i])+ratio*bind(role,cb[j]); sims=cb[:N]@unbind(role,x); pred=int(np.argmax(sims))
   rows.append({"trial":t,"score":float(pred==i),"extra":{"decoy_to_target_weight":ratio,"decoy_selected":bool(pred==j)}})
  emit("05_same_role_collision",rows)
 # 6: signed cancellation under same role
 for ratio in (.25,.5,.9,1.,1.1):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+6000+t); i,j=rng.choice(N,2,False); role=deterministic_role_vector("signed-collision",D,SEED)
   x=bind(role,cb[i])-ratio*bind(role,cb[j])
   rows.append({"trial":t,"score":float(retrieve(x,role,cb[:N],i)),"extra":{"negative_weight_ratio":ratio}})
  emit("06_signed_cancellation",rows)
 # 7: drop other branches before decode
 for keep in (0,4,8,15):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+7000+t); chosen=rng.choice(N,16,False)
   roles=[deterministic_role_vector(f"drop-{j}",D,SEED) for j in range(16)]
   x=sum((bind(roles[j],cb[idx]) for j,idx in enumerate(chosen[:keep+1])),np.zeros(D))
   rows.append({"trial":t,"score":float(retrieve(x,roles[0],cb,chosen[0])),"extra":{"other_branches_kept":keep}})
  emit("07_missing_other_branches",rows)
 # 8: floating-point summation order
 rows=[]
 for t in range(REPS):
  rng=np.random.default_rng(SEED+8000+t); idx=rng.choice(N,48,False)
  parts=np.vstack([bind(deterministic_role_vector(f"order-{j}",D,SEED),cb[i]) for j,i in enumerate(idx)])
  a=np.sum(parts,axis=0);b=np.sum(parts[rng.permutation(len(parts))],axis=0)
  rows.append({"trial":t,"score":float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-15))})
 emit("08_sum_order_sensitivity",rows)
 # 9: branch load sweep
 for k in (8,16,32,48,64):
  rows=[]
  for t in range(REPS):
   rng=np.random.default_rng(SEED+9000+t);idx=rng.choice(N,k,False)
   roles=[deterministic_role_vector(f"load-{j}",D,SEED) for j in range(k)]
   x=sum((bind(roles[j],cb[i]) for j,i in enumerate(idx)),np.zeros(D))
   rows.append({"trial":t,"score":float(np.mean([retrieve(x,roles[j],cb,idx[j]) for j in range(k)])),"extra":{"K":k}})
  emit("09_branch_load",rows)
 # 10: confidence calibration on random non-composites across input norms
 for m in (10,20):
  _,a=sample_unitary_codebook([f"ra{i}" for i in range(m)],D,SEED+m)
  _,b=sample_unitary_codebook([f"rb{i}" for i in range(m)],D,SEED+m+1)
  _,c=sample_unitary_codebook([f"rc{i}" for i in range(m)],D,SEED+m+2)
  for norm_name,scale in (("unit_l2",1/np.sqrt(D)),("sqrt_d",1.0)):
   rows=[]
   for t in range(REPS):
    rng=np.random.default_rng(SEED+10000+t);x=rng.normal(size=D)*scale
    res=resonator_factorize_3way_checked(x,a,b,c,confidence_threshold=.5)
    rows.append({"trial":t,"score":float(res["confident"]),"extra":{"codebook_size":m,"input_norm_case":norm_name,"similarity":res["similarity"]}})
   emit("10_random_input_false_confidence",rows)

if __name__=="__main__":main()
