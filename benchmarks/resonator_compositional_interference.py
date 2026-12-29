"""Does 3-way resonator return a real triple under multi-triple interference?

One target triple has weight 1; 0/1/3 distractor triples have weight 0.5.
Report exact-target recovery, any-real-component recovery, and confident
hallucination rate. Synthetic unitary codebooks, no language semantics.
"""
import json, sys
import numpy as np
sys.path.insert(0,"src")
from holoneuralese.unitary_hrr import (bind, resonator_factorize_3way_checked,
 sample_unitary_codebook)

SEED=20300106; D=512; MS=(10,20); N_DISTRACTORS=(0,1,3); TRIALS=40

def main():
 cell=0
 for m in MS:
  for nd in N_DISTRACTORS:
   rng=np.random.default_rng(SEED+cell*1009);cell+=1
   _,a=sample_unitary_codebook([f"A{i}" for i in range(m)],D,SEED+1)
   _,b=sample_unitary_codebook([f"B{i}" for i in range(m)],D,SEED+2)
   _,c=sample_unitary_codebook([f"C{i}" for i in range(m)],D,SEED+3)
   exact=[];any_real=[];false_conf=[];sims=[];steps=[]
   for _ in range(TRIALS):
    target=tuple(int(rng.integers(m)) for _ in range(3))
    distractors=set()
    while len(distractors)<nd:
     t=tuple(int(rng.integers(m)) for _ in range(3))
     if t!=target:distractors.add(t)
    triples={target:1.0,**{t:0.5 for t in distractors}}
    psi=np.zeros(D)
    for (i,j,k),w in triples.items():psi+=w*bind(bind(a[i],b[j]),c[k])
    res=resonator_factorize_3way_checked(psi,a,b,c,confidence_threshold=.5,max_iters=12)
    pred=tuple(res['indices']); exact.append(pred==target);any_real.append(pred in triples)
    false_conf.append(bool(res['confident'] and pred not in triples));sims.append(res['similarity']);steps.append(res['steps'])
   out={"kind":"cell","d":D,"codebook_size":m,"distractors":nd,"trial_count":TRIALS,
    "exact_target_rate":float(np.mean(exact)),"any_real_triple_rate":float(np.mean(any_real)),
    "confident_false_triple_rate":float(np.mean(false_conf)),"mean_similarity":float(np.mean(sims)),
    "mean_steps":float(np.mean(steps)),"confidence_threshold":.5,"target_weight":1.,"distractor_weight":.5}
   print(json.dumps(out),flush=True)

if __name__=="__main__":main()
