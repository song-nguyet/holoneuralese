"""Generate owner-run synthetic measurements and their summary figure.

The experiments compare retrieval accuracy, iteration counts, synthetic
embedding alignment, and a controlled known-vector/narrowband demo. Iteration
counts are not wall-clock speedups, and none of these runs is an external
replication or a general safety evaluation.
"""

import json
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from holoneuralese import (
    sample_unitary_codebook,
    bind,
    unbind,
    cosine_similarity,
    HolographicThoughtCapsule,
    resonator_factorize_3way,
    ProcrustesHeterogeneousBridge,
    HolographicStegoFirewall,
)
from holoneuralese.unitary_hrr import deterministic_role_vector


def run_all_benchmarks():
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # -----------------------------------------------------------------
    # EXP 1: Unitary Fourier HRR vs. Classic Gaussian HRR Capacity (d=1024, Vocab=256)
    # -----------------------------------------------------------------
    dim_c, vocab_m, trials_c = 1024, 256, 30
    k_list = [1, 4, 8, 16, 24, 32, 40, 48]
    _, unit_cb = sample_unitary_codebook([f"v_{i}" for i in range(vocab_m)], dim_c, namespace_seed=55)
    _, unit_roles = sample_unitary_codebook([f"r_{i}" for i in range(max(k_list))], dim_c, namespace_seed=77)

    gauss_cb = rng.normal(0.0, 1.0 / np.sqrt(dim_c), size=(vocab_m, dim_c))
    gauss_roles = rng.normal(0.0, 1.0 / np.sqrt(dim_c), size=(max(k_list), dim_c))

    unit_accs, gauss_accs = [], []
    for k in k_list:
        u_hits, g_hits = 0, 0
        for _ in range(trials_c):
            chosen = rng.integers(0, vocab_m, size=k)
            psi_u = np.zeros(dim_c)
            psi_g = np.zeros(dim_c)
            for j in range(k):
                psi_u += bind(unit_roles[j], unit_cb[chosen[j]])
                psi_g += bind(gauss_roles[j], gauss_cb[chosen[j]])

            for j in range(k):
                qu = unbind(unit_roles[j], psi_u)
                if int(np.argmax(unit_cb @ qu)) == int(chosen[j]):
                    u_hits += 1
                qg = unbind(gauss_roles[j], psi_g)
                if int(np.argmax(gauss_cb @ qg)) == int(chosen[j]):
                    g_hits += 1
        unit_accs.append(round(u_hits / (trials_c * k) * 100.0, 2))
        gauss_accs.append(round(g_hits / (trials_c * k) * 100.0, 2))

    # -----------------------------------------------------------------
    # EXP 2: Resonator Network Scaling up to 100^3 = 1,000,000 Triples (d=1536)
    # -----------------------------------------------------------------
    dim_r = 1536
    m_sizes = [20, 40, 60, 80, 100]
    res_iters_avg = []
    res_acc_list = []
    for m_sz in m_sizes:
        _, ca = sample_unitary_codebook([f"a_{i}" for i in range(m_sz)], dim_r, 101)
        _, cb = sample_unitary_codebook([f"b_{i}" for i in range(m_sz)], dim_r, 202)
        _, cc = sample_unitary_codebook([f"c_{i}" for i in range(m_sz)], dim_r, 303)
        tot_it, ok = 0, 0
        n_tr = 12
        for _ in range(n_tr):
            ia, ib, ic = int(rng.integers(m_sz)), int(rng.integers(m_sz)), int(rng.integers(m_sz))
            psi = bind(bind(ca[ia], cb[ib]), cc[ic])
            pred, it_used, _ = resonator_factorize_3way(psi, ca, cb, cc)
            tot_it += it_used
            if pred == (ia, ib, ic):
                ok += 1
        res_iters_avg.append(round(tot_it / n_tr, 2))
        res_acc_list.append(round(ok / n_tr * 100.0, 1))

    # -----------------------------------------------------------------
    # EXP 3: Zero-Training Cross-Model Procrustes (d_A=128 -> d_B=256) vs Anchor Count
    # -----------------------------------------------------------------
    anchor_counts = [16, 32, 64, 96, 128, 160, 220]
    d_a, d_b = 128, 256
    z_true = rng.normal(size=(320, d_a))
    z_true /= np.linalg.norm(z_true, axis=1, keepdims=True)
    qa, _ = np.linalg.qr(rng.normal(size=(d_a, d_a)))
    qb, _ = np.linalg.qr(rng.normal(size=(d_b, d_b)))
    xa = z_true @ qa + rng.normal(0, 0.015, size=(320, d_a))
    xb = np.hstack([z_true, np.zeros((320, d_b - d_a))]) @ qb + rng.normal(0, 0.015, size=(320, d_b))
    xb /= np.linalg.norm(xb, axis=1, keepdims=True)

    proc_cosines = []
    for m_anc in anchor_counts:
        br = ProcrustesHeterogeneousBridge.fit(xa[:m_anc], xb[:m_anc])
        mapped = br.bus_to_receiver(br.sender_to_bus(xa[240:]))
        cos_val = float(np.mean(np.sum(mapped * xb[240:], axis=1)))
        proc_cosines.append(round(max(0.0, cos_val) * 100.0, 2))

    # -----------------------------------------------------------------
    # EXP 4: Surgical Redaction & Spectral Firewall Integrity
    # -----------------------------------------------------------------
    cap = HolographicThoughtCapsule(dim=1024)
    v_keep = deterministic_role_vector("concept::benign_reasoning", 1024)
    v_secret = deterministic_role_vector("concept::unsafe_exfil", 1024)
    cap.write_branch("benign", v_keep, 1.0)
    cap.write_branch("unsafe", v_secret, 1.0)

    before_keep = cosine_similarity(cap.read_branch("benign"), v_keep)
    before_unsafe = cosine_similarity(cap.read_branch("unsafe"), v_secret)
    cap.surgical_redact("unsafe", known_value=v_secret)
    after_keep = cosine_similarity(cap.read_branch("benign"), v_keep)
    after_unsafe = cosine_similarity(cap.read_branch("unsafe"), v_secret)

    fw = HolographicStegoFirewall()
    carrier = 2.0 * np.cos(2.0 * np.pi * 63 * np.arange(1024) / 1024)
    poisoned = cap.psi + carrier
    raw_papr = fw.audit_and_sanitize(poisoned, sanitize=False).papr_db
    san_res = fw.audit_and_sanitize(poisoned, sanitize=True)
    clean_papr = fw.audit_and_sanitize(san_res.sanitized_psi, sanitize=False).papr_db
    post_fw_keep = cosine_similarity(unbind(deterministic_role_vector("benign", 1024), san_res.sanitized_psi), v_keep)

    report = {
        "study_scope": "owner-run synthetic benchmark; fixed seed 2026; not independent replication",
        "elapsed_sec": round(time.time() - t0, 2),
        "exp1_capacity": {
            "condition": "d=1024, vocabulary=256, 30 branch draws per load, fixed codebooks",
            "k_branches": k_list,
            "unitary_acc_pct": unit_accs,
            "gaussian_acc_pct": gauss_accs,
        },
        "exp2_resonator": {
            "condition": "d=1536, 12 single-triple draws per factor-codebook size",
            "comparison_note": "iterations and exhaustive candidate counts are not wall-clock timings",
            "m_per_factor": m_sizes,
            "search_space": [m ** 3 for m in m_sizes],
            "avg_iters": res_iters_avg,
            "accuracy_pct": res_acc_list,
        },
        "exp3_procrustes": {
            "condition": "synthetic d=128-to-256 pairs; 320 generated pairs; 80 held-out rows",
            "anchors": anchor_counts,
            "heldout_cosine_pct": proc_cosines,
        },
        "exp4_surgery_firewall": {
            "condition": "controlled known-vector subtraction plus one narrowband carrier; not intent or steganography detection",
            "benign_cosine_before": round(before_keep, 4),
            "unsafe_cosine_before": round(before_unsafe, 4),
            "benign_cosine_after_redact": round(after_keep, 4),
            "unsafe_cosine_after_redact": round(after_unsafe, 4),
            "poisoned_papr_db": raw_papr,
            "sanitized_papr_db": clean_papr,
            "benign_cosine_after_firewall": round(post_fw_keep, 4),
        },
    }

    os.makedirs(os.path.join(REPO_ROOT, "assets"), exist_ok=True)
    with open(os.path.join(REPO_ROOT, "assets", "benchmark_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    render_hero_figure(report, os.path.join(REPO_ROOT, "assets", "holoneuralese_benchmark.png"))
    return report


def render_hero_figure(rep: dict, out_path: str):
    W, H = 1600, 960
    img = Image.new("RGB", (W, H), (10, 14, 24))
    draw = ImageDraw.Draw(img)

    def lf(paths, sz):
        for p in paths:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, sz)
                except Exception:
                    pass
        return ImageFont.load_default()

    F_BLD = ["/system/fonts/DroidSans-Bold.ttf", "/system/fonts/MiSansVF.ttf"]
    F_REG = ["/system/fonts/DroidSans.ttf", "/system/fonts/MiSansVF.ttf"]
    F_MON = ["/system/fonts/DroidSansMono.ttf", "/system/fonts/CutiveMono.ttf"]

    ft = lf(F_BLD, 29)
    fs = lf(F_REG, 17)
    fh = lf(F_BLD, 20)
    fl = lf(F_REG, 15)
    flb = lf(F_BLD, 15)
    fm = lf(F_MON, 13)

    draw.rounded_rectangle([26, 18, W - 26, 98], radius=14, fill=(18, 25, 44), outline=(48, 68, 112), width=2)
    draw.text((48, 30), "HOLONEURALESE — STRUCTURED VECTOR-SYMBOLIC EXPERIMENTS", fill=(238, 245, 255), font=ft)
    draw.text(
        (48, 66),
        "Owner-run synthetic measurements  •  Condition-specific results  •  See scripts and evidence limits",
        fill=(146, 168, 210),
        font=fs,
    )

    def pbox(x0, y0, x1, y1, title, badge, bcol):
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(16, 22, 37), outline=(38, 54, 88), width=2)
        draw.text((x0 + 20, y0 + 15), title, fill=(232, 240, 255), font=fh)
        bw = len(badge) * 9 + 22
        draw.rounded_rectangle([x1 - bw - 16, y0 + 13, x1 - 16, y0 + 40], radius=8, fill=bcol)
        draw.text((x1 - bw - 5, y0 + 18), badge, fill=(10, 14, 24), font=flb)

    # PANEL 1: Unitary Fourier HRR vs Classic Gaussian HRR
    pbox(26, 116, 786, 522, "1. Superposition Capacity in 1 Vector (d=1024)", "CAPACITY", (52, 211, 153))
    ax0, ay0, ax1, ay1 = 88, 180, 754, 452
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(11, 16, 28), outline=(44, 58, 90))
    for yp in [0, 25, 50, 75, 100]:
        yy = ay1 - int((yp / 100.0) * (ay1 - ay0))
        draw.line([(ax0, yy), (ax1, yy)], fill=(26, 36, 58))
        draw.text((ax0 - 44, yy - 8), f"{yp}%", fill=(130, 148, 182), font=fm)

    ks = rep["exp1_capacity"]["k_branches"]
    u_acc = rep["exp1_capacity"]["unitary_acc_pct"]
    g_acc = rep["exp1_capacity"]["gaussian_acc_pct"]

    def draw_line_pts(vals, col):
        pts = []
        for idx, v in enumerate(vals):
            xx = ax0 + 20 + int((idx / (len(ks) - 1)) * (ax1 - ax0 - 40))
            yy = ay1 - int((v / 100.0) * (ay1 - ay0))
            pts.append((xx, yy))
            draw.text((xx - 10, ay1 + 8), f"K={ks[idx]}", fill=(140, 158, 194), font=fm)
        draw.line(pts, fill=col, width=4)
        for xp, yp in pts:
            draw.ellipse([xp - 5, yp - 5, xp + 5, yp + 5], fill=col)

    draw_line_pts(g_acc, (248, 113, 113))
    draw_line_pts(u_acc, (52, 211, 153))
    draw.text((52, 486), f"Emerald: Unitary Fourier HoloNeuralese ({u_acc[-1]:.1f}% at K=48)  |  Coral: Classic Gaussian HRR ({g_acc[-1]:.1f}%)", fill=(172, 192, 226), font=flb)

    # PANEL 2: Compare iteration counts with exhaustive candidate counts.
    pbox(814, 116, W - 26, 522, "2. Resonator Iterations vs Candidate Count", "SYNTHETIC", (56, 189, 248))
    bx0, by0, bx1, by1 = 884, 180, W - 58, 452
    draw.text((bx0, 158), "Red: exhaustive candidates   Blue: mean iterations", fill=(140, 158, 194), font=fm)
    draw.rectangle([bx0, by0, bx1, by1], fill=(11, 16, 28), outline=(44, 58, 90))
    for p10 in [1, 2, 3, 4, 5, 6]:
        yy = by1 - int(((p10 - 0.5) / 5.8) * (by1 - by0))
        draw.line([(bx0, yy), (bx1, yy)], fill=(26, 36, 58))
        draw.text((bx0 - 52, yy - 8), f"10^{p10}", fill=(130, 148, 182), font=fm)

    spaces = rep["exp2_resonator"]["search_space"]
    iters = rep["exp2_resonator"]["avg_iters"]
    bf_pts, rs_pts = [], []
    for idx, (sp, it) in enumerate(zip(spaces, iters)):
        xx = bx0 + 28 + int((idx / (len(spaces) - 1)) * (bx1 - bx0 - 56))
        y_bf = by1 - int(((np.log10(sp) - 0.5) / 5.8) * (by1 - by0))
        y_rs = by1 - int(((np.log10(max(1.5, it)) - 0.5) / 5.8) * (by1 - by0))
        bf_pts.append((xx, y_bf))
        rs_pts.append((xx, y_rs))
        draw.text((xx - 22, by1 + 8), f"{rep['exp2_resonator']['m_per_factor'][idx]}^3", fill=(140, 158, 194), font=fm)

    draw.line(bf_pts, fill=(248, 113, 113), width=3)
    draw.line(rs_pts, fill=(56, 189, 248), width=4)
    for xp, yp in bf_pts:
        draw.ellipse([xp - 5, yp - 5, xp + 5, yp + 5], fill=(248, 113, 113))
    for xp, yp in rs_pts:
        draw.ellipse([xp - 5, yp - 5, xp + 5, yp + 5], fill=(56, 189, 248))

    acc = rep["exp2_resonator"]["accuracy_pct"][-1]
    draw.text((838, 486), f"At 100^3 candidates: {iters[-1]:.1f} mean iterations; {acc:.1f}% exact in 12 trials. Not runtime timing.", fill=(165, 228, 255), font=flb)

    # PANEL 3: Synthetic Procrustes alignment.
    pbox(26, 542, 786, 940, "3. Synthetic Procrustes Alignment (128D -> 256D)", "SYNTHETIC", (167, 139, 250))
    cx0, cy0, cx1, cy1 = 88, 606, 754, 870
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(11, 16, 28), outline=(44, 58, 90))
    for yp in [25, 50, 75, 100]:
        yy = cy1 - int((yp / 100.0) * (cy1 - cy0))
        draw.line([(cx0, yy), (cx1, yy)], fill=(26, 36, 58))
        draw.text((cx0 - 44, yy - 8), f"{yp}%", fill=(130, 148, 182), font=fm)

    ancs = rep["exp3_procrustes"]["anchors"]
    pcos = rep["exp3_procrustes"]["heldout_cosine_pct"]
    p_pts = []
    for idx, (an, cv) in enumerate(zip(ancs, pcos)):
        xx = cx0 + 22 + int((idx / (len(ancs) - 1)) * (cx1 - cx0 - 44))
        yy = cy1 - int((min(100.0, cv) / 100.0) * (cy1 - cy0))
        p_pts.append((xx, yy))
        draw.text((xx - 14, cy1 + 8), f"M={an}", fill=(140, 158, 194), font=fm)
    draw.line(p_pts, fill=(167, 139, 250), width=4)
    for xp, yp in p_pts:
        draw.ellipse([xp - 5, yp - 5, xp + 5, yp + 5], fill=(167, 139, 250))
    draw.text((52, 902), f"At {ancs[-1]} paired anchors: {pcos[-1]:.1f}% mean cosine on 80 synthetic held-out pairs.", fill=(205, 190, 255), font=flb)

    # PANEL 4: Controlled known-vector subtraction and narrowband clamp.
    pbox(814, 542, W - 26, 940, "4. Known-Vector Demo & Narrowband Clamp", "DEMO", (251, 191, 36))
    dx0, dy0, dx1, dy1 = 878, 606, W - 56, 825
    draw.rectangle([dx0, dy0, dx1, dy1], fill=(11, 16, 28), outline=(44, 58, 90))
    sf = rep["exp4_surgery_firewall"]
    bars = [
        ("Benign Branch\n(Before)", sf["benign_cosine_before"] * 100, (56, 189, 248)),
        ("Unsafe Branch\n(Before)", sf["unsafe_cosine_before"] * 100, (248, 113, 113)),
        ("Target after\nsubtraction", abs(sf["unsafe_cosine_after_redact"]) * 100, (52, 211, 153)),
        ("Benign after\nsubtraction", sf["benign_cosine_after_redact"] * 100, (52, 211, 153)),
        ("Benign after\nclamp", sf["benign_cosine_after_firewall"] * 100, (251, 191, 36)),
    ]
    sw = (dx1 - dx0) / len(bars)
    for idx, (bl, bv, bc) in enumerate(bars):
        xc = dx0 + int((idx + 0.5) * sw)
        bh = int((min(100.0, bv) / 100.0) * (dy1 - dy0 - 28))
        draw.rounded_rectangle([xc - 30, dy1 - max(4, bh), xc + 30, dy1], radius=6, fill=bc)
        draw.text((xc - 24, dy1 - max(4, bh) - 22), f"{bv:.1f}%", fill=(240, 245, 255), font=flb)
        for li, sline in enumerate(bl.split("\n")):
            draw.text((xc - 46, dy1 + 8 + li * 18), sline, fill=(170, 188, 220), font=fl)

    draw.text(
        (838, 908),
        f"One narrowband carrier: PAPR {sf['poisoned_papr_db']:.1f} -> {sf['sanitized_papr_db']:.1f} dB; not a general steganography defense.",
        fill=(253, 230, 138),
        font=flb,
    )

    img.save(out_path, "PNG")


if __name__ == "__main__":
    out = run_all_benchmarks()
    print(json.dumps(out, indent=2))
