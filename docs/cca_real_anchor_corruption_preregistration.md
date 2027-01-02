# Real-embedding CCA anchor-corruption stress test / Thử sức CCA với anchor ghép cặp bị nhiễm lỗi trên embedding thật

**Protocol locked 2027-01-02 before outcomes for this corruption study are computed.** The pinned datasets and embeddings existed from earlier work. This tests paired-anchor quality with real model embeddings; it is not an independent replication.

## Question and primary decision

How does CCA r=32 compare with centered-forward Procrustes when a known fraction of its 512 paired calibration anchors have the wrong MiniLM↔E5 correspondence? The primary cell is Banking77/E5 candidate retrieval at K=32/g4 with 20% anchor corruption. The primary contrast is CCA r=32 minus centered-forward Procrustes, paired by replicate. Directional evidence requires the percentile-bootstrap 95% CI lower bound above zero; the materiality threshold is +5 percentage points. The secondary comparison with native E5 self-space uses a −5 pp non-inferiority margin, passed only when the paired CI lower bound exceeds −5 pp. Other corruption rates, target pools and loads are descriptive and cannot replace the primary endpoint.

## Frozen data and models

- **Calibration source:** `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`, 3,080 unique texts, ordered length-prefixed UTF-8 SHA-256 `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`.
- **Evaluation pools:** same Banking77 pool (candidate rows exclude that replicate's 512 anchors), `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation` (872 texts, hash `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`), and `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test` (7,600 texts, hash `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`). All three pools have zero pairwise exact-string overlap. Labels are not loaded or used.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. All vectors are 384-dimensional, finite and L2-normalized. Exact NPZ file hashes are written to metadata.

## Anchor corruption and evaluation

Use 50 replicates. In each, sample 512 Banking77 anchor rows without replacement using `anchor_seed = 23310021 + 1000037*r`. The five corruption levels use exactly 0, 26, 51, 102 or 205 poisoned pairs (0%, 5.078%, 9.961%, 19.922%, 40.039%). One random ordering of the 512 anchor positions is fixed per replicate. At each nonzero level, take the first n positions as that condition's nested poison set and cyclically derange the E5 partners within that set. This guarantees every poisoned anchor has a different E5 partner while preserving the E5-vector multiset within the poisoned subset. MiniLM anchor vectors and all unpoisoned pairs stay fixed. Fit CCA and centered-forward Procrustes separately at each corruption level from the resulting 512 pairs.

For each replicate and target pool, sample 256 candidate items once; reuse those IDs across all poison levels and map methods. Banking77 candidates exclude the 512 calibration anchors; cross-domain candidates come from the full target pool, whose exact overlap with all Banking77 text is zero. Fit maps only on Banking77 calibration anchors; target candidates and labels never enter fitting.

Five native controls (MiniLM self-space, E5 self-space and unaligned MiniLM against E5 candidates) are measured once per target/replicate. At each of five corruption levels, evaluate centered-forward Procrustes and rank-32 paired CCA. The fixed grid is K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), role namespace seed 2026. Run g4 throughout; at the primary Banking77/20%-poison/K=32 cell also run f16 and i4 for both mapped methods. Every score uses actual NTP encode/decode and `decode_all_residual(..., refine_passes=8)`.

Use anchor seed `23310021 + 1000037*r`; poison-order seed `24310027 + 1000039*r`; candidate seed `25310033 + 1048583*r + 1009*target_index`; capsule seed `26310039 + 65539*r`; target index order is Banking77=0, SST-2=1, AG News=2. Bootstrap 50 paired replicate-level differences with 10,000 percentile resamples, seed 20270102. Candidate subsets overlap across replicates, so CIs are conditional on each pinned pool; average the four capsule scores within each replicate before inference.

Prespecified contrasts: CCA minus centered Procrustes for every target × poison level × K; CCA at 20% minus clean CCA at K=32 for each target; and primary 20%-poison CCA minus E5 self-space at Banking77/K=32. Planned output: 6,050 cell rows, 121 summaries, 55 paired contrasts and one metadata row. Publish aggregate scores and hashes only; do not publish texts, labels, embeddings or per-sentence predictions.

## Interpretation limits

The “poison” is a controlled correspondence error, not adversarial model behavior or a measured field failure rate. The same pinned encoders and owner-run pools are used. Results test robustness to shuffled paired anchors for MiniLM→E5 with rank 32; they do not establish safety, general-purpose interoperability, task utility or tolerance to every kind of anchor defect. The primary evaluation candidates are disjoint from calibration anchors, but Banking77 anchors and in-domain candidates come from the same pinned test text pool.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-02 trước khi tính kết quả của phép thử nhiễm lỗi này.** Bộ dữ liệu và embedding đã ghim tồn tại từ nghiên cứu trước. Đây là phép thử chất lượng cặp anchor trên embedding model thật, không phải tái lập độc lập.

### Câu hỏi và tiêu chí chính

CCA r=32 so với Procrustes thuận có trừ trung bình như thế nào khi một tỷ lệ anchor hiệu chỉnh trong 512 cặp MiniLM/E5 bị ghép sai? Ô chính là truy hồi ứng viên Banking77/E5 tại K=32/g4 với 20% anchor nhiễm lỗi. Contrast chính là CCA r=32 trừ Procrustes, ghép cặp theo replicate. Bằng chứng cùng chiều yêu cầu cận dưới CI bootstrap percentile 95% lớn hơn 0; ngưỡng thực tiễn là +5 điểm phần trăm. So sánh phụ với E5 tự thân dùng biên không kém hơn −5 pp và chỉ đạt khi cận dưới CI ghép cặp lớn hơn −5 pp. Các mức nhiễm, pool đích và tải khác chỉ mô tả, không thay endpoint chính.

### Dữ liệu và model cố định

Miền hiệu chỉnh là Banking77 test đã ghim, 3.080 câu duy nhất; các pool đánh giá là Banking77, SST-2 validation (872 câu) và AG News test (7.600 câu). Hash văn bản có thứ tự được ghi ở phần tiếng Anh. Ba pool không có chuỗi chính xác trùng theo từng cặp. Không tải hay sử dụng nhãn. Sender là MiniLM-L6-v2, receiver là E5-small-v2 theo đúng revision ghi phía trên; vector 384 chiều, hữu hạn và chuẩn hóa L2. Hash NPZ chính xác nằm trong metadata.

### Nhiễm lỗi anchor và đánh giá

Chạy 50 replicate. Mỗi replicate lấy không hoàn lại 512 anchor Banking77 theo `anchor_seed = 23310021 + 1000037*r`. Năm mức nhiễm dùng đúng 0, 26, 51, 102 hoặc 205 cặp sai (0%, 5,078%, 9,961%, 19,922%, 40,039%). Cố định một thứ tự ngẫu nhiên của 512 vị trí anchor cho mỗi replicate. Ở từng mức khác 0, chọn n vị trí đầu làm tập nhiễm lồng nhau rồi tráo vòng E5 trong tập đó, đảm bảo mỗi anchor bị nhiễm nhận partner E5 khác, đồng thời giữ nguyên đa tập vector E5 trong tập nhiễm. Vector anchor MiniLM và các cặp không nhiễm giữ nguyên. Fit riêng CCA và Procrustes ở từng mức trên 512 cặp sau nhiễm.

Mỗi replicate/pool đích chỉ lấy 256 ứng viên một lần rồi dùng chung ID cho mọi mức nhiễm và phương pháp. Ứng viên Banking77 loại khỏi 512 anchor; pool miền khác không trùng chuỗi với bất kỳ văn bản Banking77 nào. Ánh xạ chỉ fit trên anchor Banking77; ứng viên và nhãn đích không tham gia fit.

Ba baseline native (MiniLM tự thân, E5 tự thân, MiniLM chưa căn chỉnh đối chiếu ứng viên E5) được chấm một lần cho từng target/replicate. Ở mỗi trong năm mức nhiễm, chấm Procrustes và CCA hạng 32. Grid cố định K={16,32,48}, bốn cấu hình capsule mỗi replicate/mức tải, trọng số U(0.5,1.0), seed namespace 2026. Mọi ô chạy g4; riêng ô chính Banking77/nhiễm 20%/K=32 chạy thêm f16 và i4 cho hai phương pháp ánh xạ. Mọi điểm số đi qua NTP encode/decode thật và `decode_all_residual(..., refine_passes=8)`.

Seed anchor `23310021 + 1000037*r`; seed thứ tự nhiễm `24310027 + 1000039*r`; seed ứng viên `25310033 + 1048583*r + 1009*target_index`; seed capsule `26310039 + 65539*r`; chỉ số target là Banking77=0, SST-2=1, AG News=2. Bootstrap 50 delta ghép cặp cấp replicate với 10.000 mẫu percentile, seed 20270102. Tập ứng viên giữa replicate có chồng lấp, nên CI có điều kiện theo từng pool đã ghim; trung bình bốn capsule trong mỗi replicate trước khi suy luận.

Contrast định trước: CCA trừ Procrustes ở mọi target × mức nhiễm × K; CCA nhiễm 20% trừ CCA sạch tại K=32 ở mỗi target; và CCA nhiễm 20% trừ E5 tự thân tại Banking77/K=32. Artifact dự kiến có 6.050 dòng cell, 121 summary, 55 contrast ghép cặp và một dòng metadata. Chỉ công bố điểm tổng hợp và hash; không đẩy văn bản, nhãn, embedding hay dự đoán từng câu.

### Giới hạn diễn giải

“Nhiễm” ở đây là lỗi ghép cặp có kiểm soát, không phải hành vi đối kháng của model hay tỷ lệ lỗi thực địa đã đo. Dùng cùng encoder ghim và pool do chủ dự án chạy. Kết quả chỉ kiểm tra độ bền với anchor ghép sai cho MiniLM→E5, hạng 32; không chứng minh an toàn, tương tác tổng quát, ích lợi tác vụ hoặc chịu được mọi kiểu lỗi anchor. Ứng viên chính rời khỏi anchor hiệu chỉnh, nhưng anchor và ứng viên Banking77 cùng thuộc một pool test đã ghim.
