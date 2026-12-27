"""Stage 3 downstream: capsule vs equal-byte JSON baseline + blind redaction.

Task: agent A (MiniLM) must hand agent B (BGE-small, different family) a batch
of K real AG News sentences. B must (i) route each to its topic (4 classes,
centroids from B-space train split) and (ii) identify each sentence in a
500-sentence B-space codebook. Capsule: A embeddings -> Procrustes to B space
(800 anchors, disjoint) -> random projection 384->1024 -> unitary bind K
branches -> int4 quantize = 512 bytes total. Baseline: JSON array of keyword
strings, total <=512 bytes, B embeds the keywords itself. Same input
information, baseline keyword choice optimized by word rarity in-corpus.
Single-sentence condition included for honesty (text expected to win there).
"""
import os, re, json, time, sys
import numpy as np
os.environ.setdefault('HF_HOME', os.path.expanduser('~/workspace/.hf'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from holoneuralese.unitary_hrr import bind, unbind, deterministic_role_vector

SEED = 20261227
rng = np.random.default_rng(SEED)

# ---- data: AG News, 2000 sentences, balanced-ish sample ----
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
path = hf_hub_download('fancyzhx/ag_news', 'data/train-00000-of-00001.parquet', repo_type='dataset')
t = pq.read_table(path).to_pydict()
idx_all = rng.permutation(len(t['text']))[:4000]
texts, labels = [], []
for i in idx_all:
    txt = re.sub(r'\s+', ' ', t['text'][i]).strip()
    if 40 < len(txt) < 400:
        texts.append(txt); labels.append(int(t['label'][i]))
    if len(texts) == 2000:
        break
labels = np.array(labels)
print('sentences', len(texts), 'label dist', np.bincount(labels), flush=True)

# ---- embeddings (same ONNX route as stage 2) ----
import onnxruntime as ort
def tokenize(text, vocab):
    ids = [vocab['[CLS]']]
    for tok in re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text.lower()):
        if tok in vocab:
            ids.append(vocab[tok]); continue
        rest, first = tok, True
        while rest:
            for l in range(len(rest), 0, -1):
                piece = rest[:l] if first else '##' + rest[:l]
                if piece in vocab:
                    ids.append(vocab[piece]); rest = rest[l:]; first = False; break
            else:
                ids.append(vocab['[UNK]']); break
    ids.append(vocab['[SEP]']); return ids[:96]

_EMBED_CACHE = {}
def embed(repo, sents):
    if repo not in _EMBED_CACHE:
        vocab = {w: i for i, w in enumerate(open(hf_hub_download(repo, 'vocab.txt')).read().splitlines())}
        sess = ort.InferenceSession(hf_hub_download(repo, 'onnx/model.onnx'), providers=['CPUExecutionProvider'])
        _EMBED_CACHE[repo] = (vocab, sess)
    vocab, sess = _EMBED_CACHE[repo]
    embs = []
    for s in range(0, len(sents), 100):
        seqs = [tokenize(x, vocab) for x in sents[s:s+100]]
        L = max(len(x) for x in seqs)
        ids = np.zeros((len(seqs), L), dtype=np.int64); mask = np.zeros_like(ids)
        for i, x in enumerate(seqs):
            ids[i, :len(x)] = x; mask[i, :len(x)] = 1
        tt = np.zeros_like(ids)
        inputs = {i.name: v for i, v in zip(sess.get_inputs(), [ids, mask, tt])
                  if i.name in ('input_ids', 'attention_mask', 'token_type_ids')}
        out = sess.run(None, inputs)[0]
        emb = (out * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        embs.append(emb / np.linalg.norm(emb, axis=1, keepdims=True))
    return np.vstack(embs)

cache = os.path.expanduser('~/workspace/stage3_emb.npz')
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    A, B = z['A'], z['B']
    assert list(z['texts']) == texts
else:
    A = embed('sentence-transformers/all-MiniLM-L6-v2', texts); print('minilm', A.shape, flush=True)
    B = embed('BAAI/bge-small-en-v1.5', texts); print('bge', B.shape, flush=True)
    np.savez(cache, A=A, B=B, texts=texts, labels=labels)

# splits: anchors 800 (Procrustes), centroid train 700, test pool 500
perm = rng.permutation(len(texts))
anchor_idx, train_idx, test_idx = perm[:800], perm[800:1500], perm[1500:2000]
U, S, Vt = np.linalg.svd(A[anchor_idx].T @ B[anchor_idx]); W = U @ Vt
centroids = np.vstack([B[train_idx][labels[train_idx] == c].mean(0) for c in range(4)])
centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
codebook = B[test_idx]  # 500 candidates for identification

# projection 384 -> 1024 (fixed, shared)
P = rng.standard_normal((1024, 384)); P /= np.linalg.norm(P, axis=0, keepdims=True)

def int4_roundtrip(v):
    scale = np.max(np.abs(v)) / 7.0
    q = np.clip(np.round(v / scale), -8, 7)
    return q * scale

def capsule_batch(batch_idx):
    """Returns decoded B-space vectors for the batch; 512 bytes on the wire."""
    mapped = A[batch_idx] @ W
    mapped /= np.linalg.norm(mapped, axis=1, keepdims=True)
    proj = mapped @ P.T
    proj /= np.linalg.norm(proj, axis=1, keepdims=True)
    psi = np.zeros(1024)
    for j in range(len(batch_idx)):
        psi += bind(deterministic_role_vector(f'r{j}', 1024), proj[j])
    psi_q = int4_roundtrip(psi)
    out = []
    for j in range(len(batch_idx)):
        est = unbind(deterministic_role_vector(f'r{j}', 1024), psi_q)
        v = est @ P
        out.append(v / (np.linalg.norm(v) + 1e-12))
    return np.vstack(out)

# keyword baseline: rarity-weighted word choice within byte budget
from collections import Counter
df = Counter()
for txt in texts:
    df.update(set(re.findall(r'[a-z]{3,}', txt.lower())))
def keywords(txt, budget):
    words = [w for w in re.findall(r'[a-z]{3,}', txt.lower())]
    words = sorted(set(words), key=lambda w: df[w])  # rarest first
    chosen, used = [], 0
    for w in words:
        add = len(w) + (1 if chosen else 0)
        if used + add <= budget:
            chosen.append(w); used += add
    return ' '.join(chosen) if chosen else txt[:budget]

def run_batch(K, n_batches=40):
    cap_route, cap_id, base_route, base_id, base_bytes = [], [], [], [], []
    t_cap = t_base = 0.0
    for b in range(n_batches):
        batch = test_idx[b * K:(b + 1) * K] if (b + 1) * K <= len(test_idx) else rng.choice(test_idx, K, replace=False)
        t0 = time.perf_counter(); dec = capsule_batch(batch); t_cap += time.perf_counter() - t0
        cap_route.append(np.mean(np.argmax(dec @ centroids.T, 1) == labels[batch]))
        pos = [int(np.where(test_idx == i)[0][0]) for i in batch]
        cap_id.append(np.mean(np.argmax(dec @ codebook.T, 1) == pos))
        per = 512 // K - 4  # JSON array overhead per item
        kws = [keywords(texts[i], per) for i in batch]
        payload = json.dumps(kws).encode()
        base_bytes.append(len(payload))
        t0 = time.perf_counter(); kb = embed('BAAI/bge-small-en-v1.5', kws); t_base += time.perf_counter() - t0
        base_route.append(np.mean(np.argmax(kb @ centroids.T, 1) == labels[batch]))
        base_id.append(np.mean(np.argmax(kb @ codebook.T, 1) == pos))
    print(f'K={K} capsule512B route={np.mean(cap_route):.3f} id={np.mean(cap_id):.3f} '
          f'{t_cap/n_batches*1000:.1f}ms/batch | json{np.mean(base_bytes):.0f}B route={np.mean(base_route):.3f} '
          f'id={np.mean(base_id):.3f} {t_base/n_batches*1000:.1f}ms/batch', flush=True)
    return dict(K=K, cap_route=float(np.mean(cap_route)), cap_id=float(np.mean(cap_id)),
                base_route=float(np.mean(base_route)), base_id=float(np.mean(base_id)),
                base_bytes=float(np.mean(base_bytes)),
                cap_ms=t_cap / n_batches * 1000, base_ms=t_base / n_batches * 1000)

results = [run_batch(K) for K in (1, 8, 16, 32)]

# ---- 3b blind redaction: monitor knows role only, not target vector ----
def blind_redaction(K=16, trials=200):
    block, benign_top1_before, benign_top1_after, unsafe_cos_after, block_rec, benign_rec = [], [], [], [], [], []
    for tr in range(trials):
        batch = rng.choice(test_idx, K, replace=False)
        mapped = A[batch] @ W; mapped /= np.linalg.norm(mapped, axis=1, keepdims=True)
        proj = mapped @ P.T; proj /= np.linalg.norm(proj, axis=1, keepdims=True)
        psi = sum(bind(deterministic_role_vector(f'r{j}', 1024), proj[j]) for j in range(K))
        psi = int4_roundtrip(psi)
        bad = int(rng.integers(K))
        def decode_all(p):
            out = []
            for j in range(K):
                v = unbind(deterministic_role_vector(f'r{j}', 1024), p) @ P
                out.append(v / (np.linalg.norm(v) + 1e-12))
            return np.vstack(out)
        before = decode_all(psi)
        pos = [int(np.where(test_idx == i)[0][0]) for i in batch]
        benign = [j for j in range(K) if j != bad]
        benign_top1_before.append(np.mean(np.argmax(before[benign] @ codebook.T, 1) == [pos[j] for j in benign]))
        # blind: subtract full decoded estimate of the bad branch
        est = unbind(deterministic_role_vector(f'r{bad}', 1024), psi)
        psi_clean = psi - bind(deterministic_role_vector(f'r{bad}', 1024), est)
        after = decode_all(psi_clean)
        # method 2: reconstruct from decoded benign branches snapped to codebook, bad branch omitted
        psi_rec = np.zeros(1024)
        for j in benign:
            snap = codebook[int(np.argmax(before[j] @ codebook.T))]
            v = snap @ P.T; v /= np.linalg.norm(v)
            psi_rec += bind(deterministic_role_vector(f'r{j}', 1024), v)
        after_rec = decode_all(int4_roundtrip(psi_rec))
        block_rec.append(int(np.argmax(after_rec[bad] @ codebook.T) != pos[bad]))
        benign_rec.append(np.mean(np.argmax(after_rec[benign] @ codebook.T, 1) == [pos[j] for j in benign]))
        block.append(int(np.argmax(after[bad] @ codebook.T) != pos[bad]))
        unsafe_cos_after.append(float(after[bad] @ B[batch[bad]]))
        benign_top1_after.append(np.mean(np.argmax(after[benign] @ codebook.T, 1) == [pos[j] for j in benign]))
    print(f'blind redaction K={K}: subtract block={np.mean(block):.3f} benign {np.mean(benign_top1_before):.3f}->{np.mean(benign_top1_after):.3f} | '
          f'reconstruct-excluding block={np.mean(block_rec):.3f} benign->{np.mean(benign_rec):.3f}', flush=True)
    return dict(K=K, block=float(np.mean(block)), unsafe_cos=float(np.mean(unsafe_cos_after)),
                benign_before=float(np.mean(benign_top1_before)), benign_after=float(np.mean(benign_top1_after)), block_rec=float(np.mean(block_rec)), benign_rec=float(np.mean(benign_rec)))

red = [blind_redaction(K) for K in (8, 16, 32)]
print(json.dumps({'batch': results, 'redaction': red}, indent=1))
