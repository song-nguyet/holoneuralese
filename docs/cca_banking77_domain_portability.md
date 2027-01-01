# Does Banking77-trained CCA transfer across domains? / CCA fit trên Banking77 có chuyển được giữa các miền không?

## English

### Result in one sentence

Rank-32 CCA retained a small, repeatable advantage over centered Procrustes on cross-domain targets, but it did **not** retain the large Banking77 effect: on the preregistered SST-2/E5/K=32 cell, the gain was only **+1.922 percentage points**, below the +5 pp materiality threshold, and CCA remained **83.938 pp below native E5 self-space**. The result is evidence of limited transfer, not practical cross-domain equivalence.

### Question and frozen protocol

The protocol was committed before this run's capsule outcomes. For each of 50 paired replicates, rank-32 CCA and centered-forward orthogonal Procrustes were fitted using only 512 paired MiniLM/receiver anchors from Banking77. Both maps were frozen and applied to 256 candidates in each target pool. Labels were not read. There were five target/receiver pairs: Banking77/E5, SST-2/E5, AG News/E5, Banking77/BGE and AG News/BGE. K was 16, 32 or 48, with four capsule compositions per replicate and load. All cells used g4; the primary SST-2/E5/K=32 cell also used f16 and i4.

The primary endpoint was SST-2/E5/K=32/g4, CCA r=32 minus centered-forward Procrustes. The preregistered material threshold was +5 pp. Directional evidence required the paired-bootstrap CI lower bound above zero. E5 self-space was a secondary −5 pp non-inferiority comparison. CIs use 10,000 percentile bootstrap resamples of 50 replicate-level paired deltas, seed 20270102. Candidate subsets overlap across replicates, so the intervals are conditional on the pinned candidate pool.

### Primary result: SST-2 / E5, K=32

| Method | Capsule Top-1 | 95% replicate-bootstrap CI |
|---|---:|---:|
| MiniLM self-space | 100.000% | 100.000–100.000% |
| E5 self-space | 87.875% | 84.375–90.984% |
| Centered-forward Procrustes, Banking77-fit | 2.016% | 1.609–2.438% |
| CCA r=32, Banking77-fit | 3.938% | 3.422–4.453% |

The paired CCA-minus-Procrustes gain was **+1.922 pp [95% CI +1.172, +2.688]**, positive in 38/50 replicates. It clears the directional criterion, but misses the +5 pp materiality criterion. CCA minus E5 self-space was **−83.938 pp [−87.062, −80.547]**, far outside the registered −5 pp non-inferiority margin. At the same primary cell, CCA Top-1 was 3.672% with f16 and 3.922% with i4, so changing wire precision did not alter the conclusion.

### K=32 transfer checks

| Target / receiver | CCA r=32 | Centered forward | Paired Δ CCA − centered (95% CI) | CCA − receiver self |
|---|---:|---:|---:|---:|
| Banking77 / E5 | 80.156% | 33.016% | **+47.141 pp** [+45.000, +49.141], 50/50 positive | −0.359 pp [−4.454, +3.719] |
| SST-2 / E5 (primary) | 3.938% | 2.016% | **+1.922 pp** [+1.172, +2.688], 38/50 positive | −83.938 pp [−87.062, −80.547] |
| AG News / E5 | 5.156% | 2.359% | +2.797 pp [+2.047, +3.578], 38/50 positive | −84.141 pp [−86.938, −81.172] |
| Banking77 / BGE | 84.531% | 36.031% | **+48.500 pp** [+46.516, +50.562], 50/50 positive | −14.391 pp [−16.266, −12.500] |
| AG News / BGE | 5.906% | 2.891% | +3.016 pp [+2.422, +3.609], 45/50 positive | −94.078 pp [−94.578, −93.594] |

The large K=32 gain reproduced when Banking77 candidates were evaluated with a Banking77-fitted map. On both cross-domain pools, the point gains were much smaller and all CCA results stayed far below receiver self-space. These secondary contrasts were not multiplicity-adjusted and are descriptive.

The paired CCA-minus-centered gain also depended on load:

| Target / receiver | K=16 | K=32 | K=48 |
|---|---:|---:|---:|
| Banking77 / E5 | +23.375 pp | +47.141 pp | +8.406 pp |
| SST-2 / E5 | +3.438 pp | +1.922 pp | +1.448 pp |
| AG News / E5 | +6.281 pp | +2.797 pp | +1.260 pp |
| Banking77 / BGE | +12.969 pp | +48.500 pp | +10.875 pp |
| AG News / BGE | +7.969 pp | +3.016 pp | +1.646 pp |

The cross-domain K=16 gains for AG News exceed +5 pp, but K=16 was not the primary endpoint. They do not reverse the preregistered K=32 conclusion and should be followed up only with a new, specific protocol if that load is of practical interest.

### Interpretation

The test supports a narrow statement: fitting CCA on Banking77 can improve MiniLM-to-E5/BGE codebook identity recovery relative to a centered orthogonal map on the measured target pools, but the size of that improvement collapses when candidates come from SST-2 or AG News. The Banking77 effect is therefore strongly domain-dependent in this experiment. On SST-2, CCA rose above the 1/256 random-choice reference, but recovered only 3.94% of branches and was nowhere near native E5 retrieval. This does not establish a useful general-purpose cross-domain adapter.

This is codebook identity recovery over natural-text embeddings, not sentiment, news-topic or banking-intent classification, and it is not a test of agent utility or arbitrary LLM hidden-state exchange. The same encoder checkpoints appear in fit and evaluation. In the Banking77 reference cells, anchors and candidates are disjoint rows from the same pinned test text pool; this is an in-pool transfer check, not a separate Banking77 train/test split. SST-2 was used in earlier project studies, and the work is owner-run rather than independently reproduced. Exact text overlap between Banking77 and each cross-domain pool was zero.

### Reproduction and artifact

The frozen plan is [`cca_banking77_domain_portability_preregistration.md`](cca_banking77_domain_portability_preregistration.md); the runner is [`cca_banking77_train_domain_portability.py`](../benchmarks/cca_banking77_train_domain_portability.py). Inputs are the eight pinned, paired embedding NPZ files listed by SHA-256 in the metadata row. Re-run by supplying them through the runner's `--agnews-*`, `--sst2-*` and `--banking77-*` arguments. The aggregate result file has 4,250 cell rows, 85 summaries, 45 paired contrasts and one metadata row. It contains no text, labels, vectors or per-sentence predictions.

Result JSONL SHA-256: `091de4e23760ecf533e24fb5e357adfbd6b5beafa99214ab3dc14929b29361cb`.

## Tiếng Việt

### Kết quả trong một câu

CCA hạng 32 vẫn tạo lợi thế nhỏ, lặp lại được so với Procrustes có trừ trung bình trên miền đích khác, nhưng **không** giữ được hiệu ứng lớn đã thấy trong miền Banking77: ở ô SST-2/E5/K=32 đăng ký trước, mức tăng chỉ **+1,922 điểm phần trăm**, thấp hơn ngưỡng thực tiễn +5 pp; CCA còn kém E5 tự thân **83,938 pp**. Đây là bằng chứng chuyển miền hạn chế, không phải tương đương hữu dụng giữa các miền.

### Câu hỏi và protocol cố định

Protocol được commit trước khi tính kết quả capsule của lượt chạy này. Trong mỗi 50 replicate ghép cặp, CCA hạng 32 và Procrustes trực giao thuận có trừ trung bình chỉ được fit trên 512 anchor MiniLM/receiver thuộc Banking77. Hai ánh xạ sau đó được đóng băng và áp dụng lên 256 ứng viên ở từng pool đích. Không đọc nhãn. Có năm cặp miền/receiver: Banking77/E5, SST-2/E5, AG News/E5, Banking77/BGE và AG News/BGE. K bằng 16, 32 hoặc 48, với bốn cấu hình capsule cho mỗi replicate và mức tải. Mọi ô dùng g4; riêng ô chính SST-2/E5/K=32 chạy thêm f16 và i4.

Endpoint chính là SST-2/E5/K=32/g4, CCA r=32 trừ Procrustes thuận. Ngưỡng thực tiễn đăng ký trước là +5 pp. Bằng chứng cùng chiều yêu cầu cận dưới CI bootstrap ghép cặp lớn hơn 0. E5 tự thân là đối chiếu phụ không kém hơn với biên −5 pp. CI dùng bootstrap percentile 10.000 lần trên 50 delta cấp replicate, seed 20270102. Tập ứng viên giữa các replicate chồng lấp, nên CI có điều kiện trên pool đã ghim.

### Kết quả chính: SST-2 / E5, K=32

| Phương pháp | Top-1 capsule | CI bootstrap replicate 95% |
|---|---:|---:|
| MiniLM tự thân | 100,000% | 100,000–100,000% |
| E5 tự thân | 87,875% | 84,375–90,984% |
| Procrustes thuận fit Banking77 | 2,016% | 1,609–2,438% |
| CCA r=32 fit Banking77 | 3,938% | 3,422–4,453% |

Delta CCA trừ Procrustes là **+1,922 pp [CI 95% +1,172, +2,688]**, dương ở 38/50 replicate. Kết quả đạt tiêu chí cùng chiều nhưng không đạt ngưỡng thực tiễn +5 pp. CCA trừ E5 tự thân là **−83,938 pp [−87,062, −80,547]**, cách rất xa biên không kém hơn −5 pp đã đăng ký. Ở cùng ô chính, CCA đạt 3,672% với f16 và 3,922% với i4; đổi độ chính xác truyền không làm thay đổi kết luận.

### Kiểm tra chuyển miền tại K=32

| Miền đích / receiver | CCA r=32 | Procrustes thuận | Delta ghép cặp CCA − Procrustes (CI 95%) | CCA − receiver tự thân |
|---|---:|---:|---:|---:|
| Banking77 / E5 | 80,156% | 33,016% | **+47,141 pp** [+45,000, +49,141], dương 50/50 | −0,359 pp [−4,454, +3,719] |
| SST-2 / E5 (chính) | 3,938% | 2,016% | **+1,922 pp** [+1,172, +2,688], dương 38/50 | −83,938 pp [−87,062, −80,547] |
| AG News / E5 | 5,156% | 2,359% | +2,797 pp [+2,047, +3,578], dương 38/50 | −84,141 pp [−86,938, −81,172] |
| Banking77 / BGE | 84,531% | 36,031% | **+48,500 pp** [+46,516, +50,562], dương 50/50 | −14,391 pp [−16,266, −12,500] |
| AG News / BGE | 5,906% | 2,891% | +3,016 pp [+2,422, +3,609], dương 45/50 | −94,078 pp [−94,578, −93,594] |

Mức tăng K=32 rất lớn được lặp lại khi ứng viên Banking77 được đánh giá bằng ánh xạ fit trên Banking77. Trên cả hai pool khác miền, mức tăng nhỏ hơn nhiều và tất cả kết quả CCA vẫn thấp xa receiver tự thân. Các contrast phụ này chưa điều chỉnh kiểm định đa bội và chỉ mang tính mô tả.

Mức tăng ghép cặp CCA trừ Procrustes cũng phụ thuộc tải:

| Miền đích / receiver | K=16 | K=32 | K=48 |
|---|---:|---:|---:|
| Banking77 / E5 | +23,375 pp | +47,141 pp | +8,406 pp |
| SST-2 / E5 | +3,438 pp | +1,922 pp | +1,448 pp |
| AG News / E5 | +6,281 pp | +2,797 pp | +1,260 pp |
| Banking77 / BGE | +12,969 pp | +48,500 pp | +10,875 pp |
| AG News / BGE | +7,969 pp | +3,016 pp | +1,646 pp |

Ở K=16, mức tăng trên AG News vượt +5 pp, nhưng K=16 không phải endpoint chính. Các kết quả này không đảo ngược kết luận đã đăng ký tại K=32; nếu mức tải đó quan trọng trong ứng dụng, cần một protocol riêng trước khi chạy tiếp.

### Diễn giải

Thí nghiệm ủng hộ một nhận định hẹp: CCA fit trên Banking77 có thể cải thiện khả năng tìm đúng danh tính codebook MiniLM→E5/BGE so với ánh xạ trực giao đã trừ trung bình trên những pool đích đã đo, nhưng mức cải thiện giảm mạnh khi ứng viên đến từ SST-2 hoặc AG News. Trong lượt đo này, hiệu ứng Banking77 phụ thuộc miền rõ rệt. Ở SST-2, CCA vượt mức tham chiếu chọn ngẫu nhiên 1/256 nhưng chỉ khôi phục đúng 3,94% nhánh, thấp rất xa khả năng truy hồi E5 tự thân. Thí nghiệm này chưa chứng minh được một adapter chuyển miền tổng quát có ích.

Endpoint là truy hồi danh tính codebook trên embedding của văn bản tự nhiên, không phải phân loại cảm xúc, chủ đề tin tức hay ý định ngân hàng; đây cũng không phải kiểm tra ích lợi agent hoặc trao đổi hidden state tùy ý giữa LLM. Cùng checkpoint encoder được dùng ở cả fit và đánh giá. Với ô Banking77 tham chiếu, anchor và ứng viên là các dòng rời nhau nhưng cùng một pool test Banking77 đã ghim; đây là kiểm tra chuyển trong pool, không phải tách riêng train/test Banking77. SST-2 từng xuất hiện trong nghiên cứu trước của dự án; nghiên cứu này do chủ dự án chạy và chưa được tái lập độc lập. Không có chuỗi văn bản trùng chính xác giữa Banking77 và từng pool khác miền.

### Tái lập và artifact

Kế hoạch đã khóa: [`cca_banking77_domain_portability_preregistration.md`](cca_banking77_domain_portability_preregistration.md); runner: [`cca_banking77_train_domain_portability.py`](../benchmarks/cca_banking77_train_domain_portability.py). Đầu vào là tám file embedding NPZ đã ghim, hash SHA-256 nằm trong dòng metadata. Chạy lại bằng cách truyền chúng qua các tham số `--agnews-*`, `--sst2-*` và `--banking77-*`. JSONL tổng hợp có 4.250 cell, 85 summary, 45 contrast ghép cặp và một dòng metadata; không chứa văn bản, nhãn, vector hay dự đoán từng câu.

SHA-256 JSONL kết quả: `091de4e23760ecf533e24fb5e357adfbd6b5beafa99214ab3dc14929b29361cb`.
