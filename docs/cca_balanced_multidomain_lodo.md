# Can balanced multi-domain anchors improve CCA transfer? / Anchor đa miền cân bằng có cải thiện chuyển miền CCA không?

## English

### Main finding

On the preregistered held-out SST-2/E5/K=32 cell, balanced two-domain CCA reached **7.078%** capsule Top-1. That was **+1.352 percentage points** over the arithmetic mean of the Banking77-only and AG-News-only CCA fits (95% paired bootstrap CI **+0.641 to +2.102**, positive in 30/50 replicates). The gain is directional but below the registered +5 pp material threshold. The mixed fit also scored 0.438 pp below AG-News-only CCA at the point estimate; that paired CI crossed zero. Balanced anchor mixing helped over the average single-source fit, but did not show a material improvement or beat the best single-source point estimate.

### Design

The protocol was committed before this study's capsule outcomes. Three leave-one-domain-out folds used Banking77, SST-2 and AG News. Each fit used exactly 512 paired MiniLM/E5 anchors: 512 from source A, 512 from source B, or a balanced 256+256 mixture. The third domain was held out entirely from fitting. All three domain pools have zero pairwise exact-text overlap; labels were not loaded. Fifty replicate draws used the same held-out candidate IDs and capsule selections across the map conditions within a fold. Candidate subsets overlap across replicates, so intervals are conditional on each pinned target pool.

CCA rank was fixed at 32. The primary contrast is balanced-mixture CCA minus the mean of the two single-source CCA scores at SST-2/E5/K=32/g4. A positive CI lower bound is directional evidence; a point estimate of at least +5 pp is the registered materiality rule. Secondary checks compare balanced CCA with balanced centered-forward Procrustes and with native E5 self-space (−5 pp non-inferiority margin).

### Primary fold: SST-2 held out

| Fit/evaluation condition | Capsule Top-1 | 95% replicate-bootstrap CI |
|---|---:|---:|
| E5 self-space | 85.812% | 82.000–89.312% |
| CCA, 512 Banking77 anchors | 3.938% | 3.453–4.422% |
| CCA, 512 AG News anchors | 7.516% | 6.859–8.188% |
| Centered Procrustes, balanced 256+256 anchors | 3.344% | 2.891–3.812% |
| CCA r=32, balanced 256+256 anchors | 7.078% | 6.469–7.734% |

The registered primary delta, balanced CCA minus the mean single-source CCA score, was **+1.352 pp [95% CI +0.641, +2.102]**. It passed the directional rule, not the +5 pp materiality rule. Balanced CCA minus balanced Procrustes was **+3.734 pp [2.891, 4.547]**, positive in 44/50 replicates but also below +5 pp. Balanced CCA minus E5 self-space was **−78.734 pp [−82.422, −74.969]**, far outside the registered −5 pp non-inferiority margin.

By source, pooled CCA was **+3.141 pp [2.375, 3.906]** above Banking77-only CCA, but **−0.438 pp [−1.266, +0.453]** versus AG-News-only CCA. Thus the mixture improved on the weaker single source and approached the stronger source without a clear gain over it. The nominal random-choice reference for a 256-item codebook is 0.391%; the 7.078% result is above that reference, while remaining far below native E5 retrieval.

At this primary cell, balanced CCA scored 7.078% in g4, 7.734% in f16 and 6.844% in i4. These are point estimates; the preregistered endpoint remains g4.

### Other held-out folds at K=32

| Held-out target | Source A CCA | Source B CCA | Balanced CCA | Balanced centered Procrustes | Receiver self-space |
|---|---:|---:|---:|---:|---:|
| SST-2 | Banking77 3.938% | AG News 7.516% | 7.078% | 3.344% | 85.812% |
| AG News | Banking77 5.062% | SST-2 7.828% | 7.703% | 4.266% | 88.641% |
| Banking77 | SST-2 5.656% | AG News 6.297% | 7.047% | 3.656% | 74.938% |

These folds are descriptive. At K=32, balanced CCA exceeded balanced Procrustes in all three folds: +3.734 pp on SST-2, +3.438 pp on AG News and +3.391 pp on Banking77. All three paired CIs excluded zero, while each point estimate stayed below +5 pp. Balanced CCA beat source A in each fold. Against source B, it was slightly below on SST-2 (−0.438 pp, CI crosses zero), slightly below on AG News (−0.125 pp, CI crosses zero), and above on Banking77 (+0.750 pp, CI −0.266 to +1.766).

Balanced CCA minus balanced Procrustes depended strongly on load:

| Held-out target | K=16 | K=32 | K=48 |
|---|---:|---:|---:|
| SST-2 | +8.312 pp | +3.734 pp | +1.667 pp |
| AG News | +9.188 pp | +3.438 pp | +1.917 pp |
| Banking77 | +8.438 pp | +3.391 pp | +1.427 pp |

The three K=16 secondary point estimates exceeded +5 pp; K=32 and K=48 did not. The primary decision was fixed at K=32, so this load pattern does not replace it.

### Interpretation and limits

Balanced multi-domain anchors gave a modest improvement over the average of two single-domain CCA fits in the primary fold, and the gain over balanced Procrustes was consistently positive. The result did not reach the registered material threshold, did not clearly beat the better single-source CCA fit, and remained about 79 pp below E5 self-space. It supports testing domain-diverse calibration as a small improvement to this measured identity-retrieval setup, not a general or useful cross-model adapter claim.

The endpoint is synthetic codebook identity recovery over natural-text embeddings, not sentiment, news-topic or banking-intent classification, natural-language understanding, agent utility or arbitrary LLM hidden-state exchange. The same encoder checkpoints and previously studied data pools are used; this is owner-run work, not external replication. The three folds cover only three English domains and one MiniLM→E5 pair. Candidate subsets overlap across replicates, and confidence intervals are conditional on each fixed target pool.

### Reproduction and artifact

The frozen plan is [`cca_balanced_multidomain_lodo_preregistration.md`](cca_balanced_multidomain_lodo_preregistration.md); the runner is [`cca_balanced_multidomain_lodo.py`](../benchmarks/cca_balanced_multidomain_lodo.py). Supply the six pinned MiniLM/E5 NPZ files with `--agnews-*`, `--sst2-*` and `--banking77-*`. The JSONL contains 4,950 cell rows, 99 summaries, 47 paired contrasts and one metadata record. It contains no text, labels, embeddings or per-sentence predictions.

Result JSONL SHA-256: `b795037a7cfd4060ce6f1333785dea3d56606845727eda35b37ff1e78ef34f98`.

## Tiếng Việt

### Kết quả chính

Ở ô SST-2/E5/K=32 giữ ngoài và đăng ký trước, CCA hạng 32 fit trên hỗn hợp hai miền đạt **7,078%** Top-1 capsule. Kết quả cao hơn **1,352 điểm phần trăm** so với trung bình số học của hai fit CCA đơn miền Banking77 và AG News (CI bootstrap ghép cặp 95% **+0,641 đến +2,102**, dương ở 30/50 replicate). Delta dương nhưng thấp hơn ngưỡng thực tiễn +5 pp đã khóa. Ước lượng điểm của fit hỗn hợp cũng thấp hơn CCA chỉ fit trên AG News 0,438 pp; CI ghép cặp bao gồm 0. Hỗn hợp anchor cải thiện so với trung bình hai fit đơn miền, nhưng chưa cho thấy mức tăng thực tiễn đáng kể hay vượt fit đơn miền tốt nhất theo ước lượng điểm.

### Thiết kế

Protocol được commit trước khi có điểm capsule của nghiên cứu này. Có ba fold giữ lại lần lượt Banking77, SST-2 và AG News. Mỗi fit dùng đúng 512 cặp anchor MiniLM/E5: 512 từ nguồn A, 512 từ nguồn B, hoặc hỗn hợp cân bằng 256+256. Miền thứ ba hoàn toàn không tham gia fit. Ba pool không có chuỗi chính xác trùng nhau theo từng cặp; không tải nhãn. Trong mỗi fold, 50 replicate dùng chung ID ứng viên đích và cấu hình capsule giữa các phương pháp. Pool ứng viên giữa các replicate có chồng lấp, nên CI có điều kiện theo pool đích đã ghim.

Hạng CCA được cố định ở 32. Contrast chính là CCA hỗn hợp trừ trung bình hai điểm CCA đơn miền tại SST-2/E5/K=32/g4. Cận dưới CI dương là bằng chứng cùng chiều; ước lượng điểm ít nhất +5 pp mới đạt ngưỡng thực tiễn đã đăng ký. Kiểm tra phụ so CCA hỗn hợp với Procrustes hỗn hợp và E5 tự thân (biên không kém hơn −5 pp).

### Fold chính: giữ SST-2 ngoài

| Điều kiện fit/đánh giá | Top-1 capsule | CI bootstrap replicate 95% |
|---|---:|---:|
| E5 tự thân | 85,812% | 82,000–89,312% |
| CCA fit trên 512 anchor Banking77 | 3,938% | 3,453–4,422% |
| CCA fit trên 512 anchor AG News | 7,516% | 6,859–8,188% |
| Procrustes, hỗn hợp 256+256 anchor | 3,344% | 2,891–3,812% |
| CCA r=32, hỗn hợp 256+256 anchor | 7,078% | 6,469–7,734% |

Delta chính đã đăng ký, CCA hỗn hợp trừ trung bình CCA đơn miền, là **+1,352 pp [CI 95% +0,641, +2,102]**. Kết quả đạt tiêu chí cùng chiều, chưa đạt ngưỡng thực tiễn +5 pp. CCA hỗn hợp trừ Procrustes hỗn hợp là **+3,734 pp [2,891, 4,547]**, dương ở 44/50 replicate nhưng vẫn dưới +5 pp. CCA hỗn hợp trừ E5 tự thân là **−78,734 pp [−82,422, −74,969]**, thấp xa biên không kém hơn −5 pp.

Theo nguồn, CCA hỗn hợp cao hơn CCA chỉ fit Banking77 **+3,141 pp [2,375, 3,906]**, nhưng thấp hơn CCA chỉ fit AG News **−0,438 pp [−1,266, +0,453]**. Vì vậy, hỗn hợp cải thiện so với nguồn đơn yếu hơn và tiến gần nguồn tốt hơn, nhưng chưa có lợi thế rõ so với nguồn tốt hơn. Mốc chọn ngẫu nhiên danh nghĩa với codebook 256 phần tử là 0,391%; kết quả 7,078% cao hơn mốc đó, nhưng còn rất xa E5 tự thân.

Ở ô chính, CCA hỗn hợp đạt 7,078% với g4, 7,734% với f16 và 6,844% với i4. Đây là ước lượng điểm; endpoint chính vẫn là g4.

### Các fold giữ miền khác tại K=32

| Miền đích giữ ngoài | CCA nguồn A | CCA nguồn B | CCA hỗn hợp | Procrustes hỗn hợp | Receiver tự thân |
|---|---:|---:|---:|---:|---:|
| SST-2 | Banking77 3,938% | AG News 7,516% | 7,078% | 3,344% | 85,812% |
| AG News | Banking77 5,062% | SST-2 7,828% | 7,703% | 4,266% | 88,641% |
| Banking77 | SST-2 5,656% | AG News 6,297% | 7,047% | 3,656% | 74,938% |

Các fold này mang tính mô tả. Tại K=32, CCA hỗn hợp cao hơn Procrustes hỗn hợp ở cả ba fold: +3,734 pp trên SST-2, +3,438 pp trên AG News và +3,391 pp trên Banking77. Cả ba CI ghép cặp đều không chứa 0, nhưng mọi ước lượng điểm đều dưới +5 pp. CCA hỗn hợp vượt nguồn A trong cả ba fold. So với nguồn B, nó thấp nhẹ ở SST-2 (−0,438 pp, CI chứa 0), thấp nhẹ ở AG News (−0,125 pp, CI chứa 0) và cao hơn ở Banking77 (+0,750 pp, CI −0,266 đến +1,766).

Delta CCA hỗn hợp trừ Procrustes hỗn hợp phụ thuộc mạnh vào tải:

| Miền đích giữ ngoài | K=16 | K=32 | K=48 |
|---|---:|---:|---:|
| SST-2 | +8,312 pp | +3,734 pp | +1,667 pp |
| AG News | +9,188 pp | +3,438 pp | +1,917 pp |
| Banking77 | +8,438 pp | +3,391 pp | +1,427 pp |

Ba ước lượng phụ tại K=16 vượt +5 pp; K=32 và K=48 thì không. Quyết định chính đã cố định ở K=32 nên xu hướng tải này không thay thế endpoint.

### Diễn giải và giới hạn

Anchor đa miền cân bằng cải thiện vừa phải so với trung bình hai fit CCA đơn miền ở fold chính; lợi thế so với Procrustes hỗn hợp cũng dương ổn định. Kết quả chưa đạt ngưỡng thực tiễn đã đăng ký, chưa vượt rõ CCA đơn miền tốt hơn và vẫn kém E5 tự thân khoảng 79 pp. Kết quả ủng hộ việc nghiên cứu hiệu chỉnh anchor đa dạng miền như một cải thiện nhỏ cho cấu hình truy hồi danh tính đã đo, không chứng minh adapter tổng quát hay hữu dụng giữa các model.

Endpoint là truy hồi danh tính codebook tổng hợp trên embedding văn bản tự nhiên, không phải phân loại cảm xúc/chủ đề tin tức/ý định ngân hàng, hiểu ngôn ngữ, ích lợi agent hay trao đổi hidden state tùy ý giữa LLM. Cùng checkpoint encoder và các pool từng được nghiên cứu trước vẫn được dùng; đây là nghiên cứu do chủ dự án chạy, không phải tái lập bên ngoài. Ba fold chỉ bao phủ ba miền tiếng Anh và một cặp MiniLM→E5. Tập ứng viên chồng lấp giữa replicate, CI có điều kiện theo pool đích cố định.

### Tái lập và artifact

Protocol đã khóa: [`cca_balanced_multidomain_lodo_preregistration.md`](cca_balanced_multidomain_lodo_preregistration.md); runner: [`cca_balanced_multidomain_lodo.py`](../benchmarks/cca_balanced_multidomain_lodo.py). Truyền sáu file NPZ MiniLM/E5 đã ghim qua `--agnews-*`, `--sst2-*` và `--banking77-*`. JSONL có 4.950 dòng cell, 99 summary, 47 contrast ghép cặp và một dòng metadata; không chứa văn bản, nhãn, embedding hay dự đoán từng câu.

SHA-256 JSONL kết quả: `b795037a7cfd4060ce6f1333785dea3d56606845727eda35b37ff1e78ef34f98`.
