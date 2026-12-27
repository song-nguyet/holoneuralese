"""Stage 4: scale + performance checks (2026-12-27).

4a. Capacity rule K ~= d/21 (Top-1 >= 95%) at d=1024/4096/8192, K up to 256.
4c. Procrustes fit time: full SVD vs randomized SVD at d=1024, real anchors
    if ~/workspace/real_emb2000.npz exists, else synthetic.
4b. Rust FFT timing is done outside this script (cargo bench / binary);
    see README Stage-4 note for machine/date/command or the honest
    "not re-measured" statement.
Seed 20261227 throughout.
"""
import sys, time
import numpy as np

sys.path.insert(0, "src")
from holoneuralese.unitary_hrr import HolographicThoughtCapsule, sample_unitary_codebook

rng = np.random.default_rng(20261227)

print("== 4a capacity sweep (codebook 512, 10 trials) ==")
for dim, Ks in [(1024, [32, 48, 64]), (4096, [128, 192, 256]), (8192, [256, 384])]:
    for K in Ks:
        accs = []
        for _ in range(10):
            names = [f"v{i}" for i in range(512)]
            _, cb = sample_unitary_codebook(names, dim, namespace_seed=int(rng.integers(10**9)))
            cap = HolographicThoughtCapsule(dim=dim)
            chosen = rng.choice(512, K, replace=False)
            for j, idx in enumerate(chosen):
                cap.write_branch(f"r{j}", cb[idx])
            correct = sum(
                cap.decode_against_codebook(f"r{j}", names, cb)[0][0] == names[idx]
                for j, idx in enumerate(chosen)
            )
            accs.append(correct / K)
        print(f"d={dim} K={K} d/K={dim/K:.1f} top1={np.mean(accs):.4f} +- {np.std(accs):.4f}", flush=True)

print("== 4c procrustes fit time d=1024 ==")
try:
    z = np.load("/home/hatch/workspace/real_emb2000.npz", allow_pickle=True)
    A0, B0 = z["A"].astype(np.float64), z["B"].astype(np.float64)
    # lift 384d real embeddings to 1024d by fixed random projection (timing test)
    P = rng.standard_normal((384, 1024)) / np.sqrt(384)
    A, B = A0 @ P, B0 @ P
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    print("anchors: real MiniLM/BGE 2000 words projected to 1024d")
except Exception as e:
    print("synthetic anchors", e)
    A = rng.standard_normal((2000, 1024)); B = A @ np.linalg.qr(rng.standard_normal((1024, 1024)))[0]
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)

for n_anchor in (500, 1000, 1500):
    tr, te = np.arange(n_anchor), np.arange(n_anchor, 2000)
    t0 = time.perf_counter()
    U, S, Vt = np.linalg.svd(A[tr].T @ B[tr]); W = U @ Vt
    t_full = time.perf_counter() - t0
    P_te = A[te] @ W; P_te /= np.linalg.norm(P_te, axis=1, keepdims=True)
    top1_full = np.mean(np.argmax(P_te @ B.T, axis=1) == te)
    for rank in (128, 256):
        # randomized SVD of M=A^T B
        t0 = time.perf_counter()
        M = A[tr].T @ B[tr]
        Om = rng.standard_normal((1024, rank + 10))
        Q, _ = np.linalg.qr(M @ Om)
        for _ in range(2):
            Q, _ = np.linalg.qr(M @ (M.T @ Q))
        U2, S2, Vt2 = np.linalg.svd(Q.T @ M, full_matrices=False)
        Wr = (Q @ U2) @ Vt2
        t_rand = time.perf_counter() - t0
        P_te = A[te] @ Wr; P_te /= np.linalg.norm(P_te, axis=1, keepdims=True)
        top1_r = np.mean(np.argmax(P_te @ B.T, axis=1) == te)
        print(f"anchors={n_anchor} rank={rank} full={t_full:.3f}s top1={top1_full:.3f} "
              f"rand={t_rand:.3f}s top1={top1_r:.3f}", flush=True)
