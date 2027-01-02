# How much anchor mismatch can CCA tolerate? / CCA chịu được bao nhiêu anchor ghép sai?

## English

### Main finding

At the preregistered 20% corruption level (102 of 512 E5 partners cyclically deranged), Banking77/E5/K=32 CCA r=32 scored **38.734%** capsule Top-1 versus **25.125%** for centered-forward Procrustes. The paired advantage was **+13.609 percentage points [95% CI +11.312, +15.922]**, positive in 48/50 replicates and above the registered +5 pp material threshold. CCA still lost **42.516 pp [−45.422, −39.562]** versus its clean-anchor score and was **44.094 pp [−48.328, −40.062]** below E5 self-space. Thus CCA retained a useful relative advantage over Procrustes at 20% mismatch in this one measured setting, while absolute recovery degraded substantially.

At 40% corruption, CCA and Procrustes were nearly tied: **18.156%** versus **17.062%**, paired delta **+1.094 pp [−0.156, +2.359]**. The CI includes zero, so the study gives no directional evidence that CCA remains better at this highest mismatch level.

### Frozen design

The protocol and runner were published before computing the complete outcome file. Fifty replicates used 512 paired MiniLM/E5 anchors sampled from Banking77. The E5 partner indices were cyclically deranged within nested sets of 0, 26, 51, 102 and 205 positions, equivalent to 0%, 5.078%, 9.961%, 19.922% and 40.039%. This preserves the E5-vector multiset within the affected subset while assigning every affected MiniLM anchor a different partner. Maps were fitted anew at each corruption rate.

Candidate pools were fixed within each replicate and reused across methods and corruption rates. Banking77 candidates excluded all 512 anchor rows; SST-2 and AG News have no exact-string overlap with Banking77. Three native controls were scored once, and both centered-forward Procrustes and CCA r=32 were scored at each noise level on Banking77, SST-2 and AG News. The primary endpoint was Banking77/K=32/g4 at 102 poisoned pairs. At that cell, f16 and i4 were also measured. CIs are percentile bootstrap intervals over 50 paired replicate-level deltas (10,000 resamples, seed 20270102); candidate subsets overlap, so intervals are conditional on each fixed pool.

### K=32 results by corruption level

| Target | Corrupt pairs | CCA r=32 | Centered Procrustes | Paired CCA − Procrustes, 95% CI | Positive replicates |
|---|---:|---:|---:|---:|---:|
| Banking77 | 0/512 | 81.250% | 31.984% | +49.266 pp [46.500, 51.719] | 50/50 |
| Banking77 | 26/512 | 67.344% | 29.969% | +37.375 pp [34.500, 40.141] | 50/50 |
| Banking77 | 51/512 | 57.641% | 28.344% | +29.297 pp [27.156, 31.391] | 50/50 |
| Banking77 | 102/512 | 38.734% | 25.125% | **+13.609 pp [11.312, 15.922]** | **48/50** |
| Banking77 | 205/512 | 18.156% | 17.062% | +1.094 pp [−0.156, 2.359] | 27/50 |
| SST-2 | 0/512 | 3.828% | 1.688% | +2.141 pp [1.438, 2.828] | 39/50 |
| SST-2 | 26/512 | 3.422% | 1.750% | +1.672 pp [1.062, 2.281] | 37/50 |
| SST-2 | 51/512 | 2.875% | 1.766% | +1.109 pp [0.703, 1.531] | 32/50 |
| SST-2 | 102/512 | 2.281% | 1.547% | +0.734 pp [0.234, 1.250] | 29/50 |
| SST-2 | 205/512 | 1.688% | 1.297% | +0.391 pp [−0.047, 0.828] | 22/50 |
| AG News | 0/512 | 4.656% | 2.359% | +2.297 pp [1.688, 2.922] | 38/50 |
| AG News | 26/512 | 4.062% | 2.391% | +1.672 pp [1.000, 2.406] | 36/50 |
| AG News | 51/512 | 3.812% | 2.141% | +1.672 pp [1.031, 2.359] | 35/50 |
| AG News | 102/512 | 2.953% | 1.844% | +1.109 pp [0.531, 1.688] | 33/50 |
| AG News | 205/512 | 1.594% | 1.469% | +0.125 pp [−0.234, 0.484] | 23/50 |

At 20% corruption on Banking77, the secondary self-space comparison was **−44.094 pp [−48.328, −40.062]**, failing the registered −5 pp non-inferiority margin. The 20%-poisoned CCA score was **38.719%** under f16 and **38.688%** under i4, close to g4's 38.734%; wire precision does not explain the corruption loss.

### Interpretation

The controlled mismatch sweep shows two things in this benchmark. First, rank-32 CCA loses substantial absolute accuracy as paired anchor correspondences are corrupted: Banking77 Top-1 fell from 81.250% at 0% corruption to 38.734% at 19.922%, then 18.156% at 40.039%. Second, centered Procrustes also degrades, so CCA retained a large relative advantage through 20%; at 40%, that relative advantage was no longer distinguishable from zero. Cross-domain SST-2 and AG News scores were low even with clean anchors, and the CCA−Procrustes gap stayed small at every corruption level.

This is evidence about one synthetic corruption mechanism applied to natural-text MiniLM/E5 embeddings, not a field corruption rate. The cyclic derangement creates wrong correspondences while preserving each corrupted subset's E5 marginal vectors; it does not model semantically similar false matches, duplicates, coordinated attacks or missing anchors. The test uses one model pair, owner-run data and a Banking77 anchor pool. It is codebook identity recovery, not intent classification, agent utility, safety or general latent-state interoperability. Banking77 calibration anchors and in-domain candidates are disjoint rows from the same pinned test pool, not a separate source-domain train/test split.

### Reproduction and artifact

Frozen protocol: [`cca_real_anchor_corruption_preregistration.md`](cca_real_anchor_corruption_preregistration.md). Runner: [`cca_real_anchor_corruption.py`](../benchmarks/cca_real_anchor_corruption.py). Result JSONL contains 6,050 cell rows, 121 summaries, 55 paired contrasts and one metadata record; no texts, labels, embeddings or per-sentence predictions are included.

Result JSONL SHA-256: `787ed75a75706dcfd3d71e504892d94bcf23865c0fc754d750140ec17725aaee`.

## Tiếng Việt

### Kết quả chính

Ở mức nhiễm 20% đã đăng ký trước (102/512 partner E5 bị tráo vòng), CCA r=32 trên Banking77/E5/K=32 đạt **38,734%** Top-1 capsule, còn Procrustes thuận đạt **25,125%**. Lợi thế ghép cặp là **+13,609 điểm phần trăm [CI 95% +11,312, +15,922]**, dương ở 48/50 replicate và vượt ngưỡng thực tiễn +5 pp đã đăng ký. Tuy nhiên, CCA vẫn giảm **42,516 pp [−45,422, −39,562]** so với anchor sạch và kém E5 tự thân **44,094 pp [−48,328, −40,062]**. Vì vậy CCA giữ lợi thế tương đối lớn hơn Procrustes ở mức ghép sai 20% trong cấu hình được đo, nhưng độ chính xác tuyệt đối đã giảm đáng kể.

Ở mức nhiễm 40%, CCA và Procrustes gần ngang nhau: **18,156%** so với **17,062%**, delta ghép cặp **+1,094 pp [−0,156, +2,359]**. CI chứa 0, nên nghiên cứu không có bằng chứng cùng chiều rằng CCA còn tốt hơn ở mức nhiễm cao nhất.

### Thiết kế đã khóa

Protocol và runner được công bố trước khi tính xong artifact kết quả. 50 replicate dùng 512 anchor MiniLM/E5 lấy từ Banking77. Chỉ số partner E5 bị tráo vòng trong các tập lồng nhau gồm 0, 26, 51, 102 và 205 vị trí, tương ứng 0%, 5,078%, 9,961%, 19,922% và 40,039%. Phép tráo giữ nguyên đa tập vector E5 trong nhóm bị nhiễm nhưng gán cho mỗi anchor MiniLM bị nhiễm một partner khác. Fit lại ánh xạ ở từng mức nhiễm.

Pool ứng viên được cố định trong mỗi replicate và dùng chung giữa các phương pháp/mức nhiễm. Ứng viên Banking77 loại cả 512 dòng anchor; SST-2 và AG News không có chuỗi chính xác trùng với Banking77. Ba baseline native được chấm một lần; Procrustes và CCA r=32 được chấm ở từng mức nhiễm trên Banking77, SST-2 và AG News. Endpoint chính là Banking77/K=32/g4 với 102 cặp bị tráo. Ô này cũng chạy f16 và i4. CI là bootstrap percentile trên 50 delta ghép cặp cấp replicate (10.000 lần, seed 20270102); tập ứng viên chồng lấp nên CI có điều kiện theo từng pool cố định.

### Kết quả K=32 theo mức nhiễm

| Miền đích | Cặp bị tráo | CCA r=32 | Procrustes thuận | Delta ghép cặp CCA − Procrustes, CI 95% | Replicate dương |
|---|---:|---:|---:|---:|---:|
| Banking77 | 0/512 | 81,250% | 31,984% | +49,266 pp [46,500, 51,719] | 50/50 |
| Banking77 | 26/512 | 67,344% | 29,969% | +37,375 pp [34,500, 40,141] | 50/50 |
| Banking77 | 51/512 | 57,641% | 28,344% | +29,297 pp [27,156, 31,391] | 50/50 |
| Banking77 | 102/512 | 38,734% | 25,125% | **+13,609 pp [11,312, 15,922]** | **48/50** |
| Banking77 | 205/512 | 18,156% | 17,062% | +1,094 pp [−0,156, 2,359] | 27/50 |
| SST-2 | 0/512 | 3,828% | 1,688% | +2,141 pp [1,438, 2,828] | 39/50 |
| SST-2 | 26/512 | 3,422% | 1,750% | +1,672 pp [1,062, 2,281] | 37/50 |
| SST-2 | 51/512 | 2,875% | 1,766% | +1,109 pp [0,703, 1,531] | 32/50 |
| SST-2 | 102/512 | 2,281% | 1,547% | +0,734 pp [0,234, 1,250] | 29/50 |
| SST-2 | 205/512 | 1,688% | 1,297% | +0,391 pp [−0,047, 0,828] | 22/50 |
| AG News | 0/512 | 4,656% | 2,359% | +2,297 pp [1,688, 2,922] | 38/50 |
| AG News | 26/512 | 4,062% | 2,391% | +1,672 pp [1,000, 2,406] | 36/50 |
| AG News | 51/512 | 3,812% | 2,141% | +1,672 pp [1,031, 2,359] | 35/50 |
| AG News | 102/512 | 2,953% | 1,844% | +1,109 pp [0,531, 1,688] | 33/50 |
| AG News | 205/512 | 1,594% | 1,469% | +0,125 pp [−0,234, 0,484] | 23/50 |

Ở mức nhiễm 20% trên Banking77, so sánh phụ với E5 tự thân là **−44,094 pp [−48,328, −40,062]**, không đạt biên không kém hơn −5 pp đã đăng ký. CCA nhiễm 20% đạt **38,719%** với f16 và **38,688%** với i4, sát mức g4 38,734%; độ chính xác wire không giải thích mức giảm do anchor sai.

### Diễn giải

Phép sweep lỗi ghép cặp có kiểm soát cho thấy hai điểm trong benchmark này. Thứ nhất, độ chính xác tuyệt đối của CCA r=32 giảm mạnh khi anchor bị ghép sai: Top-1 Banking77 giảm từ 81,250% lúc sạch xuống 38,734% ở mức 19,922%, rồi 18,156% ở mức 40,039%. Thứ hai, Procrustes cũng suy giảm, nên CCA còn lợi thế tương đối lớn đến 20%; ở 40%, lợi thế đó không còn phân biệt được với 0. SST-2 và AG News có điểm thấp ngay cả khi anchor sạch, và chênh lệch CCA−Procrustes nhỏ ở mọi mức nhiễm.

Đây là bằng chứng về một cơ chế nhiễm tổng hợp trên embedding văn bản tự nhiên MiniLM/E5, không phải tỷ lệ lỗi thực tế. Tráo vòng tạo cặp sai nhưng giữ phân phối biên E5 trong tập nhiễm; nó không mô phỏng match sai gần nghĩa, dữ liệu trùng, tấn công phối hợp hoặc thiếu anchor. Nghiên cứu dùng một cặp model, dữ liệu do chủ dự án chạy và anchor Banking77. Endpoint là truy hồi danh tính codebook, không phải phân loại ý định, ích lợi agent, an toàn hay tương tác latent tổng quát. Anchor Banking77 và ứng viên cùng miền là các dòng rời nhau của cùng pool test đã ghim, không phải hai tập train/test nguồn tách biệt.

### Tái lập và artifact

Protocol đã khóa: [`cca_real_anchor_corruption_preregistration.md`](cca_real_anchor_corruption_preregistration.md). Runner: [`cca_real_anchor_corruption.py`](../benchmarks/cca_real_anchor_corruption.py). JSONL có 6.050 dòng cell, 121 summary, 55 contrast ghép cặp và một dòng metadata; không chứa văn bản, nhãn, embedding hay dự đoán từng câu.

SHA-256 JSONL kết quả: `787ed75a75706dcfd3d71e504892d94bcf23865c0fc754d750140ec17725aaee`.
