import os, re, numpy as np
os.environ['HF_HOME']=os.path.expanduser('~/workspace/.hf')
from huggingface_hub import hf_hub_download
import onnxruntime as ort
vocab_path=hf_hub_download('sentence-transformers/all-MiniLM-L6-v2','vocab.txt')
vocab_list=open(vocab_path).read().splitlines()
words=[w for w in vocab_list if re.fullmatch(r'[a-z]{3,10}',w)]
rng=np.random.default_rng(20261227)
words=list(rng.choice(words,2000,replace=False))
print('words',len(words),words[:10],flush=True)
def embed(repo):
    vocab={w:i for i,w in enumerate(open(hf_hub_download(repo,'vocab.txt')).read().splitlines())}
    sess=ort.InferenceSession(hf_hub_download(repo,'onnx/model.onnx'),providers=['CPUExecutionProvider'])
    embs=[]
    for s in range(0,len(words),250):
        batch=words[s:s+250]
        seqs=[[vocab['[CLS]'],vocab[w],vocab['[SEP]']] for w in batch]
        ids=np.array(seqs,dtype=np.int64); mask=np.ones_like(ids); tt=np.zeros_like(ids)
        inputs={i.name:v for i,v in zip(sess.get_inputs(),[ids,mask,tt]) if i.name in ('input_ids','attention_mask','token_type_ids')}
        out=sess.run(None,inputs)[0]
        emb=out.mean(1); embs.append(emb/np.linalg.norm(emb,axis=1,keepdims=True))
    return np.vstack(embs)
A=embed('sentence-transformers/all-MiniLM-L6-v2'); print('minilm',A.shape,flush=True)
B=embed('BAAI/bge-small-en-v1.5'); print('bge',B.shape,flush=True)
np.savez(os.path.expanduser('~/workspace/real_emb2000.npz'),A=A,B=B,words=words)
for n_anchor in (200,500,1000,1500):
    tops=[];coss=[];top5=[]
    for t in range(20):
        idx=rng.permutation(len(words)); tr,te=idx[:n_anchor],idx[n_anchor:]
        U,S,Vt=np.linalg.svd(A[tr].T@B[tr]); W=U@Vt
        P=A[te]@W; P/=np.linalg.norm(P,axis=1,keepdims=True)
        sims=P@B.T
        tops.append(np.mean(np.argmax(sims,axis=1)==te))
        top5.append(np.mean([te[i] in np.argpartition(-sims[i],5)[:5] for i in range(len(te))]))
        coss.append(np.mean(np.sum(P*B[te],axis=1)))
    print(n_anchor,'heldout',len(words)-n_anchor,'top1',round(float(np.mean(tops)),3),'top5',round(float(np.mean(top5)),3),'cos',round(float(np.mean(coss)),3),flush=True)
