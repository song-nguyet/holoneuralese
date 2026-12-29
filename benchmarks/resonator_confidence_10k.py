"""10,000 real API calls for resonator confidence calibration.

5,000 random non-composites and 5,000 exact composites at d=64, codebook
size 6. Inputs are tested at scales 1e-4, 1, and 1e4. This is deliberately a
small-d stress configuration for throughput; it does not claim billion runs.
"""
import json,sys,time
import numpy as np
sys.path.insert(0,"src")
from holoneuralese.unitary_hrr import bind,resonator_factorize_3way_checked,sample_unitary_codebook

SEED=20300108; D=64; M=6; PER_CELL=1667; SCALES=(1e-4,1.,1e4); THRESHOLD=.5

def main():
 _,a=sample_unitary_codebook([f"a{i}" for i in range(M)],D,SEED+1)
 _,b=sample_unitary_codebook([f"b{i}" for i in range(M)],D,SEED+2)
 _,c=sample_unitary_codebook([f"c{i}" for i in range(M)],D,SEED+3)
 summaries=[];start=time.perf_counter()
 for kind in ("null","composite"):
  for scale in SCALES:
   rng=np.random.default_rng(SEED+int(scale*10000)+ (0 if kind=="null" else 91))
   confident=0;correct=0;scores=[];calls=0
   for t in range(PER_CELL):
    if kind=="null": x=rng.normal(size=D)
    else:
     i,j,k=(int(rng.integers(M)) for _ in range(3));x=bind(bind(a[i],b[j]),c[k])
    result=resonator_factorize_3way_checked(x*scale,a,b,c,confidence_threshold=THRESHOLD)
    confident+=int(result["confident"]);scores.append(result["similarity"])
    if kind=="composite": correct+=int(result["indices"]==(i,j,k))
    calls+=1
   row={"kind":"summary","input_kind":kind,"scale":scale,"calls":calls,
     "dimension":D,"codebook_size":M,"threshold":THRESHOLD,
     "confidence_rate":confident/calls,"exact_recovery_rate":correct/calls if kind=="composite" else None,
     "score_mean":float(np.mean(scores)),"score_p95":float(np.quantile(scores,.95)),
     "score_max":float(np.max(scores))}
   summaries.append(row);print(json.dumps(row),flush=True)
 print(json.dumps({"kind":"final","seed":SEED,"api_calls":PER_CELL*len(SCALES)*2,
  "elapsed_seconds":time.perf_counter()-start,"summaries":summaries}),flush=True)

if __name__=="__main__":main()
