import os,re,json,numpy as np
os.environ['HF_HOME']=os.path.expanduser('~/workspace/.hf')
import pyarrow.parquet as pq
t=pq.read_table('/tmp/stsb.parquet').to_pydict()
sents=[]
seen=set()
for col in ('sentence1','sentence2'):
    for s in t[col]:
        s=s.strip()
        if 20<len(s)<160 and s.lower() not in seen:
            seen.add(s.lower()); sents.append(s)
rng=np.random.default_rng(20261227)
sents=list(rng.choice(sents,1500,replace=False))
print('sentences',len(sents),sents[:3],flush=True)
from huggingface_hub import hf_hub_download
import onnxruntime as ort
def tokenize(text,vocab):
    ids=[vocab['[CLS]']]
    for tok in re.findall(r"[a-z0-9]+|[^\sa-z0-9]",text.lower()):
        if tok in vocab: ids.append(vocab[tok]); continue
        rest,first=tok,True
        while rest:
            for l in range(len(rest),0,-1):
                piece=rest[:l] if first else '##'+rest[:l]
                if piece in vocab: ids.append(vocab[piece]); rest=rest[l:]; first=False; break
            else: ids.append(vocab['[UNK]']); break
    ids.append(vocab['[SEP]']); return ids[:64]
def embed(repo):
    vocab={w:i for i,w in enumerate(open(hf_hub_download(repo,'vocab.txt')).read().splitlines())}
    sess=ort.InferenceSession(hf_hub_download(repo,'onnx/model.onnx'),providers=['CPUExecutionProvider'])
    embs=[]
    for s in range(0,len(sents),100):
        seqs=[tokenize(x,vocab) for x in sents[s:s+100]]
        L=max(len(x) for x in seqs)
        ids=np.zeros((len(seqs),L),dtype=np.int64); mask=np.zeros_like(ids)
        for i,x in enumerate(seqs): ids[i,:len(x)]=x; mask[i,:len(x)]=1
        tt=np.zeros_like(ids)
        inputs={i.name:v for i,v in zip(sess.get_inputs(),[ids,mask,tt]) if i.name in ('input_ids','attention_mask','token_type_ids')}
        out=sess.run(None,inputs)[0]
        emb=(out*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        embs.append(emb/np.linalg.norm(emb,axis=1,keepdims=True))
    return np.vstack(embs)
A=embed('sentence-transformers/all-MiniLM-L6-v2'); print('minilm',A.shape,flush=True)
B=embed('BAAI/bge-small-en-v1.5'); print('bge-small',B.shape,flush=True)
C=embed('BAAI/bge-base-en-v1.5'); print('bge-base',C.shape,flush=True)
np.savez(os.path.expanduser('~/workspace/stage2_emb.npz'),A=A,B=B,C=C,sents=sents)
def eval_map(X,Y,fit_fn,anchors_list):
    rows=[]
    for na in anchors_list:
        t1=[];t5=[];cs=[]
        for trial in range(10):
            idx=rng.permutation(len(sents)); tr,te=idx[:na],idx[na:na+300]
            P=fit_fn(X[tr],Y[tr],X[te]); P/=np.linalg.norm(P,axis=1,keepdims=True)
            sims=P@Y.T
            t1.append(np.mean(np.argmax(sims,axis=1)==te))
            t5.append(np.mean([te[i] in np.argpartition(-sims[i],5)[:5] for i in range(len(te))]))
            cs.append(np.mean(np.sum(P*Y[te],axis=1)))
        rows.append((na,round(float(np.mean(t1)),3),round(float(np.mean(t5)),3),round(float(np.mean(cs)),3)))
        print(rows[-1],flush=True)
    return rows
def procrustes(Xtr,Ytr,Xte):
    d=max(Xtr.shape[1],Ytr.shape[1])
    Xp=np.pad(Xtr,((0,0),(0,d-Xtr.shape[1]))); Yp=np.pad(Ytr,((0,0),(0,d-Ytr.shape[1])))
    U,S,Vt=np.linalg.svd(Xp.T@Yp); W=U@Vt
    return np.pad(Xte,((0,0),(0,d-Xte.shape[1])))@W[:,:Ytr.shape[1]]
def whiten(X):
    Xc=X-X.mean(0); U,S,Vt=np.linalg.svd(Xc,full_matrices=False)
    return Xc@Vt.T/np.maximum(S/np.sqrt(len(X)),1e-6),X.mean(0),Vt,S
def whitened(Xtr,Ytr,Xte):
    Xw,mx,Vtx,Sx=whiten(Xtr); Yw,my,Vty,Sy=whiten(Ytr)
    d=max(Xw.shape[1],Yw.shape[1])
    Xp=np.pad(Xw,((0,0),(0,d-Xw.shape[1]))); Yp=np.pad(Yw,((0,0),(0,d-Yw.shape[1])))
    U,S,Vt=np.linalg.svd(Xp.T@Yp); W=U@Vt
    Xtew=(Xte-mx)@Vtx.T/np.maximum(Sx/np.sqrt(len(Xtr)),1e-6)
    Pw=np.pad(Xtew,((0,0),(0,d-Xtew.shape[1])))@W
    # de-whiten into Y space (truncate/pad to Y dim in whitened coords)
    k=min(Pw.shape[1],Yw.shape[1])
    return Pw[:,:k]*(Sy[:k]/np.sqrt(len(Ytr)))@Vty[:k]+my
def ridge(Xtr,Ytr,Xte,lam=10.0):
    W=np.linalg.solve(Xtr.T@Xtr+lam*np.eye(Xtr.shape[1]),Xtr.T@Ytr)
    return Xte@W
res={}
print('2a sentence MiniLM->BGE-small procrustes'); res['2a']=eval_map(A,B,procrustes,(100,200,400,600,800))
print('2b asym 384->768 procrustes'); res['2b_proc']=eval_map(A,C,procrustes,(400,800,1200))
print('2b asym whitened'); res['2b_white']=eval_map(A,C,whitened,(400,800,1200))
print('2b asym ridge'); res['2b_ridge']=eval_map(A,C,ridge,(400,800,1200))
print('2b reverse 768->384 procrustes'); res['2b_rev']=eval_map(C,A,procrustes,(800,1200))
json.dump(res,open(os.path.expanduser('~/workspace/stage2_results.json'),'w'),indent=1)
print(json.dumps(res))
