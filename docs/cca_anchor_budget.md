# Rank-32 CCA anchor-budget experiment / Thí nghiệm ngân sách anchor cho CCA hạng 32

**Protocol locked 2027-01-02; results computed after the lock.** This is an owner-run sample-complexity experiment, not an independent replication.

## Result

The registered primary contrast was Banking77/E5/K=32/g4 at 256 paired anchors: rank-32 CCA minus centered-forward Procrustes. Across 50 paired replicates, CCA scored **62.469%** codebook-ID Top-1 and centered-forward scored **26.000%**. The paired gain was **+36.469 percentage points** (percentile-bootstrap 95% CI **+33.562 to +39.391 pp**; positive in **50/50** replicates). The CI is above both zero and the prespecified +5 pp practical-gain threshold. The primary criterion is met.

This metric is successful recovery of a selected codebook index after the g4 capsule encode/decode path. It is not Banking77 intent-classification accuracy or a downstream task score.

### Banking77 sample-size curve

All entries are E5 receiver, K=32, g4, averaged over 50 replicates and four capsule compositions per replicate. The difference and CI are paired within replicate.

| Banking77 paired anchors | Centered-forward Top-1 | CCA r=32 Top-1 | CCA − centered-forward (95% CI) |
|---:|---:|---:|---:|
| 64 | 11.156% | 27.766% | +16.609 pp [+15.125, +18.125] |
| 128 | 17.484% | 44.359% | +26.875 pp [+24.953, +28.859] |
| **256 (primary)** | **26.000%** | **62.469%** | **+36.469 pp [+33.562, +39.391]** |
| 512 | 32.719% | 81.250% | +48.531 pp [+45.906, +51.141] |
| 1,024 | 38.328% | 91.109% | +52.781 pp [+50.250, +55.078] |

The measured in-domain CCA score rises at every sampled anchor count. At 256 anchors, however, CCA is **18.781 pp below** the 512-anchor CCA reference (paired 95% CI **−21.891 to −15.672 pp**, higher at 4/50 replicates). Thus 256 anchors are enough to show a large advantage over the equal-budget Procrustes baseline in this fixed setup, but they do not reproduce the 512-anchor score. The experiment does not establish a minimum anchor count for an application-level quality target; no such target was registered.

At K=32, the Banking77 E5-self control scored 76.344% and the unaligned MiniLM→E5 control scored 2.031%. The 256-anchor CCA result is below E5 self-space; the 512- and 1,024-anchor results exceed this particular E5-self control. These are retrieval controls in this benchmark, not evidence of general cross-model interoperability.

### Secondary target-pool results

The secondary paired CCA-minus-Procrustes deltas at K=32 were positive at every tested anchor count, but much smaller out of domain: **+0.609 to +2.141 pp** on SST-2 and **+1.000 to +2.906 pp** on AG News. For example, with 512 anchors, CCA scored 4.047% on SST-2 and 5.047% on AG News; the corresponding E5-self controls were 84.922% and 89.781%. These descriptive results reinforce the domain limitation; they do not show useful downstream task transfer.

The paired CCA count contrasts against 512 anchors at K=32 were:

| Target pool | 64 − 512 | 128 − 512 | 256 − 512 | 1,024 − 512 |
|---|---:|---:|---:|---:|
| Banking77 | −53.484 [−55.891, −51.000] | −36.891 [−39.656, −34.062] | −18.781 [−21.891, −15.672] | +9.859 [+7.078, +12.641] |
| SST-2 | −1.469 [−2.031, −0.875] | −1.062 [−1.812, −0.312] | −0.828 [−1.422, −0.250] | +0.422 [−0.203, +1.031] |
| AG News | −1.516 [−2.250, −0.781] | −0.172 [−0.984, +0.609] | −0.156 [−0.891, +0.531] | +1.094 [+0.344, +1.844] |

Values are pp; brackets are percentile-bootstrap 95% CIs. These are secondary descriptive contrasts and were not used to redefine the primary outcome.

## Design and scope

The run used the frozen MiniLM-L6-v2 → E5-small-v2 384-dimensional embedding pair; rank 32 and covariance shrinkage `rho=0.05` were held fixed. Each replicate used nested prefixes of one seeded Banking77 anchor permutation at 64, 128, 256, 512 and 1,024 pairs. Candidate IDs were fixed across anchor counts and methods within each replicate. Banking77 candidates excluded the full 1,024-row anchor pool. The three pinned text pools had zero exact-string overlap; labels were not loaded or used. Every cell used K={16,32,48}, four capsule compositions per replicate/load, and g4 encode/decode with eight residual-refinement passes.

The paired intervals bootstrap 50 replicate-level deltas with 10,000 percentile resamples. Candidate subsets overlap across replicates, so the intervals are conditional on these fixed pools and must not be read as population-level uncertainty over new datasets. The Banking77 anchors and candidate rows are disjoint, but both come from the same pinned Banking77 test collection. This study does not test independent data collection, other encoder families, arbitrary LLM hidden states, semantic understanding, task utility, or real multi-agent communication.

Artifacts:

- Frozen protocol: [`cca_anchor_budget_preregistration.md`](cca_anchor_budget_preregistration.md)
- Runner: [`cca_anchor_budget.py`](../benchmarks/cca_anchor_budget.py)
- Cell-level and aggregate measurements, metadata and hashes: [`cca_anchor_budget_results.jsonl`](../benchmarks/cca_anchor_budget_results.jsonl)

The JSONL contains 5,850 cell rows, 117 summary rows, 57 paired-delta rows and one metadata row. It contains no source text, labels, embeddings or sentence-level predictions. SHA-256: `34cfc5e587c4b8aad58b3e932c7b98c3ebf46354bb9c4010cb3963e5dae20f1e`.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-02; kết quả được tính sau thời điểm khóa.** Đây là thí nghiệm độ phức tạp mẫu do nhóm phát triển tự chạy, không phải tái lập độc lập.

## Kết quả

Contrast chính đã đăng ký trước là Banking77/E5/K=32/g4 tại 256 anchor ghép cặp: CCA hạng 32 trừ Procrustes thuận có trừ trung bình. Trên 50 replicate ghép cặp, CCA đạt **62,469%** Top-1 mã codebook, Procrustes đạt **26,000%**. Chênh lệch ghép cặp là **+36,469 điểm phần trăm** (CI bootstrap percentile 95% **+33,562 đến +39,391 điểm**; dương ở **50/50** replicate). Cận dưới CI cao hơn cả 0 lẫn ngưỡng thực tiễn +5 điểm phần trăm đã đăng ký. Tiêu chí chính đạt.

Chỉ số này là khôi phục đúng ID codebook đã chọn sau đường truyền encode/decode capsule g4. Đây không phải độ chính xác phân loại ý định Banking77 hay điểm số tác vụ downstream.

### Đường cong số lượng anchor trên Banking77

Mọi giá trị dùng receiver E5, K=32, g4, trung bình qua 50 replicate và bốn cấu hình capsule mỗi replicate. Chênh lệch và CI được ghép cặp trong từng replicate.

| Anchor Banking77 ghép cặp | Top-1 Procrustes thuận | Top-1 CCA r=32 | CCA − Procrustes (CI 95%) |
|---:|---:|---:|---:|
| 64 | 11,156% | 27,766% | +16,609 điểm [+15,125, +18,125] |
| 128 | 17,484% | 44,359% | +26,875 điểm [+24,953, +28,859] |
| **256 (chính)** | **26,000%** | **62,469%** | **+36,469 điểm [+33,562, +39,391]** |
| 512 | 32,719% | 81,250% | +48,531 điểm [+45,906, +51,141] |
| 1.024 | 38,328% | 91,109% | +52,781 điểm [+50,250, +55,078] |

Điểm CCA trong miền Banking77 tăng ở từng mức anchor được đo. Tuy nhiên, với 256 anchor, CCA thấp hơn CCA 512 anchor **18,781 điểm** (CI ghép cặp 95% **−21,891 đến −15,672 điểm**; chỉ cao hơn ở 4/50 replicate). Vì vậy, 256 anchor đủ để cho thấy lợi thế lớn so với baseline Procrustes cùng ngân sách trong cấu hình cố định này, nhưng chưa tái tạo được điểm của 512 anchor. Thí nghiệm không xác lập số anchor tối thiểu cho một ngưỡng chất lượng ứng dụng; protocol không đăng ký ngưỡng như vậy.

Ở K=32, baseline E5 tự thân trên Banking77 đạt 76,344%; baseline MiniLM→E5 chưa căn chỉnh đạt 2,031%. CCA 256 anchor còn thấp hơn E5 tự thân; kết quả 512 và 1.024 anchor cao hơn baseline E5 tự thân cụ thể này. Đây là các baseline truy hồi trong benchmark, không chứng minh khả năng tương tác tổng quát giữa các model.

### Kết quả phụ trên pool đích khác

Delta CCA trừ Procrustes phụ ở K=32 dương tại mọi số anchor, nhưng nhỏ hơn nhiều ngoài miền huấn luyện: **+0,609 đến +2,141 điểm** trên SST-2 và **+1,000 đến +2,906 điểm** trên AG News. Chẳng hạn, với 512 anchor, CCA đạt 4,047% trên SST-2 và 5,047% trên AG News; baseline E5 tự thân tương ứng đạt 84,922% và 89,781%. Kết quả mô tả này củng cố giới hạn phụ thuộc miền dữ liệu; nó không chứng minh chuyển giao hữu ích cho tác vụ downstream.

Các contrast phụ của CCA tại từng số anchor so với 512 anchor, K=32:

| Pool đích | 64 − 512 | 128 − 512 | 256 − 512 | 1.024 − 512 |
|---|---:|---:|---:|---:|
| Banking77 | −53,484 [−55,891, −51,000] | −36,891 [−39,656, −34,062] | −18,781 [−21,891, −15,672] | +9,859 [+7,078, +12,641] |
| SST-2 | −1,469 [−2,031, −0,875] | −1,062 [−1,812, −0,312] | −0,828 [−1,422, −0,250] | +0,422 [−0,203, +1,031] |
| AG News | −1,516 [−2,250, −0,781] | −0,172 [−0,984, +0,609] | −0,156 [−0,891, +0,531] | +1,094 [+0,344, +1,844] |

Giá trị tính bằng điểm phần trăm; ngoặc vuông là CI bootstrap percentile 95%. Đây là contrast phụ mang tính mô tả, không được dùng để thay đổi kết quả chính.

## Thiết kế và phạm vi

Lượt chạy dùng cặp embedding 384 chiều MiniLM-L6-v2 → E5-small-v2 đã ghim; giữ cố định rank 32 và covariance shrinkage `rho=0.05`. Mỗi replicate lấy prefix lồng nhau từ một hoán vị anchor Banking77 có seed: 64, 128, 256, 512 và 1.024 cặp. ID ứng viên được giữ cố định qua các số anchor và phương pháp trong mỗi replicate. Ứng viên Banking77 loại cả pool 1.024 anchor. Ba pool văn bản đã ghim không có chuỗi trùng chính xác; không tải hoặc dùng nhãn. Mỗi cell dùng K={16,32,48}, bốn cấu hình capsule mỗi replicate/mức tải và encode/decode g4 với tám lượt tinh chỉnh residual.

CI ghép cặp bootstrap 50 delta cấp replicate bằng 10.000 lần lấy mẫu percentile. Tập ứng viên chồng lấp giữa replicate nên CI có điều kiện theo các pool cố định này; không được hiểu là độ bất định quần thể trên các bộ dữ liệu mới. Anchor và dòng ứng viên Banking77 tách biệt nhưng cùng thuộc một tập test Banking77 đã ghim. Nghiên cứu không kiểm tra thu thập dữ liệu độc lập, họ encoder khác, hidden state LLM bất kỳ, hiểu ngữ nghĩa, ích lợi tác vụ hay giao tiếp nhiều agent thực tế.

Artifact:

- Protocol khóa trước: [`cca_anchor_budget_preregistration.md`](cca_anchor_budget_preregistration.md)
- Runner: [`cca_anchor_budget.py`](../benchmarks/cca_anchor_budget.py)
- Đo từng cell, kết quả tổng hợp, metadata và hash: [`cca_anchor_budget_results.jsonl`](../benchmarks/cca_anchor_budget_results.jsonl)

JSONL gồm 5.850 dòng cell, 117 dòng tổng hợp, 57 delta ghép cặp và một dòng metadata. Không có văn bản nguồn, nhãn, embedding hoặc dự đoán từng câu. SHA-256: `34cfc5e587c4b8aad58b3e932c7b98c3ebf46354bb9c4010cb3963e5dae20f1e`.
