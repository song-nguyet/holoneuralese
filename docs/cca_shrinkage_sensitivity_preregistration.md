# CCA covariance-shrinkage sensitivity on real embedding pairs / Độ nhạy regularization covariance của CCA trên cặp embedding thật

**Protocol locked 2027-01-02 before capsule outcomes for this sensitivity study are computed.** The pinned datasets and embeddings existed from earlier work. This study tests one CCA hyperparameter on MiniLM→E5; it is not an independent replication.

## Question and registered stability rule

Does the Banking77 CCA r=32 retrieval result depend materially on the covariance-shrinkage coefficient? Fit maps on the same 512 paired Banking77 anchors per replicate at five fixed values, `rho ∈ {0.001, 0.01, 0.05, 0.25, 1.0}`, using `C_reg = C + rho * trace(C)/384 * I`. Apply each frozen map to shared candidates from Banking77, SST-2 and AG News.

The primary setting is Banking77/E5/K=32/g4. `rho=0.05` is the preregistered reference. The two co-primary stability contrasts are `rho=0.001 minus rho=0.05` and `rho=1.0 minus rho=0.05`, paired by replicate. Declare the endpoint shrinkage-stable only if both 95% paired-bootstrap CIs lie entirely within the equivalence interval [−5,+5] percentage points. If either interval extends beyond that interval, classify the result as not shown stable; this rule does not prove a directional degradation. Also report the full five-level score range. CCA-vs-centered-Procrustes and the other pools/loads are descriptive and do not replace the co-primary stability rule.

## Frozen data and models

- Banking77 test: `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`, 3,080 unique texts, ordered length-prefixed UTF-8 SHA-256 `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`.
- SST-2 validation: `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`, 872 texts, hash `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`.
- AG News test: `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`, 7,600 texts, hash `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
- The three pools have zero pairwise exact-string overlap. Labels are not loaded or used.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. Vectors are 384-dimensional, finite and L2-normalized. Exact input NPZ SHA-256 values are recorded in metadata.

## Sampling and methods

Use 50 replicates. Sample 512 Banking77 anchor pairs without replacement with `anchor_seed = 27310043 + 1000039*r`. Fit five CCA maps from exactly the same clean anchor pairs, changing only rho. Fit centered-forward orthogonal Procrustes once on the same anchor pairs. No target candidates or labels enter map fitting or parameter selection.

For each replicate and target domain, sample 256 candidates once and share the same IDs across all methods and rho values. Banking77 candidates exclude the 512 anchors; SST-2/AG News pools have zero exact-string overlap with the full Banking77 pool. Conditions are MiniLM self-space, E5 self-space, unaligned MiniLM against E5 candidates, centered-forward Procrustes and CCA r=32 at each of five rho values. All runs use K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), role namespace seed 2026, and actual NTP encode/decode with `decode_all_residual(..., refine_passes=8)`. Use g4 throughout; no extra wire-precision sweep is planned.

Candidate seed: `28310047 + 1048583*r + 1009*target_index`, where Banking77=0, SST-2=1 and AG News=2. Capsule seed: `29310051 + 65539*r`. Bootstrap 50 paired replicate-level deltas with 10,000 percentile resamples, seed 20270102. Candidate subsets overlap across replicates; CIs are conditional on the pinned target pools. Average four capsule outcomes within each replicate before inference.

Prespecified contrasts: CCA(rho) minus centered Procrustes for every target × rho × K; each non-reference rho minus rho=.05 at K=32 for each target; and the two co-primary extreme-rho contrasts on Banking77/K=32. Planned result artifact: 4,050 cell rows, 81 summaries, 57 paired contrasts and one metadata row. Publish hashes and aggregate scores only; do not publish texts, labels, embeddings or per-sentence predictions.

## Interpretation limits

This estimates sensitivity to one covariance regularization scalar for one encoder pair, one anchor domain and three English text pools. It does not search for a best rho, establish general CCA robustness, or demonstrate task utility. The five values were fixed prospectively; rho=.05 is included as the previous study's reference. The result is owner-run and does not establish independent reproduction. Banking77 anchors and in-domain candidates come from disjoint rows of the same pinned test pool.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-02 trước khi tính kết quả capsule của phép thử độ nhạy này.** Dữ liệu và embedding đã ghim tồn tại từ nghiên cứu trước. Nghiên cứu kiểm tra một hyperparameter CCA cho MiniLM→E5; không phải tái lập độc lập.

### Câu hỏi và quy tắc ổn định đã đăng ký

Kết quả truy hồi CCA r=32 trên Banking77 có phụ thuộc đáng kể vào hệ số shrinkage covariance không? Fit ánh xạ trên cùng 512 anchor MiniLM/E5 Banking77 mỗi replicate ở năm mức cố định `rho ∈ {0.001, 0.01, 0.05, 0.25, 1.0}`, với `C_reg = C + rho * trace(C)/384 * I`. Đóng băng mỗi ánh xạ rồi áp dụng lên cùng ứng viên Banking77, SST-2 và AG News.

Thiết lập chính là Banking77/E5/K=32/g4; `rho=0.05` là mức tham chiếu đã đăng ký. Hai contrast đồng chính là `rho=0.001 trừ rho=0.05` và `rho=1.0 trừ rho=0.05`, ghép cặp theo replicate. Chỉ kết luận ổn định theo shrinkage nếu cả hai CI bootstrap ghép cặp 95% nằm trọn trong khoảng tương đương [−5,+5] điểm phần trăm. Nếu ít nhất một CI vượt khỏi khoảng này, kết luận chưa chứng minh được ổn định; quy tắc này không tự chứng minh suy giảm có hướng. Đồng thời báo cáo khoảng biến thiên điểm số qua cả năm mức. CCA so Procrustes và các pool/tải khác chỉ mô tả, không thay thế quy tắc hai contrast chính.

### Dữ liệu và model cố định

Ba pool đã ghim là Banking77 test (3.080 câu), SST-2 validation (872 câu) và AG News test (7.600 câu); hash văn bản có thứ tự được ghi ở phần tiếng Anh. Ba pool không có chuỗi chính xác trùng nhau theo từng cặp. Không tải hay dùng nhãn. Sender là MiniLM-L6-v2, receiver là E5-small-v2 theo revision đã nêu; vector 384 chiều, hữu hạn và chuẩn hóa L2. Hash SHA-256 chính xác của từng NPZ được ghi vào metadata.

### Lấy mẫu và phương pháp

Chạy 50 replicate. Lấy không hoàn lại 512 cặp anchor Banking77 theo `anchor_seed = 27310043 + 1000039*r`. Fit năm ánh xạ CCA từ đúng cùng các anchor sạch, chỉ đổi rho. Fit Procrustes thuận có trừ trung bình một lần trên cùng anchor. Không ứng viên hay nhãn miền đích nào tham gia fit hoặc chọn tham số.

Mỗi replicate/miền đích lấy 256 ứng viên một lần rồi dùng chung ID giữa mọi phương pháp và rho. Ứng viên Banking77 loại 512 anchor; SST-2/AG News không có chuỗi trùng với toàn pool Banking77. Điều kiện gồm MiniLM tự thân, E5 tự thân, MiniLM chưa căn chỉnh so ứng viên E5, Procrustes thuận và CCA r=32 ở mỗi trong năm mức rho. Toàn bộ dùng K={16,32,48}, bốn cấu hình capsule mỗi replicate/mức tải, trọng số U(0.5,1.0), seed namespace 2026 và NTP encode/decode thật với `decode_all_residual(..., refine_passes=8)`. Chỉ chạy g4, không thêm sweep độ chính xác wire.

Seed ứng viên: `28310047 + 1048583*r + 1009*target_index`, với Banking77=0, SST-2=1, AG News=2. Seed capsule: `29310051 + 65539*r`. Bootstrap 50 delta cấp replicate ghép cặp bằng 10.000 mẫu percentile, seed 20270102. Tập con ứng viên chồng lấp giữa replicate; CI có điều kiện trên pool đích đã ghim. Lấy trung bình bốn capsule trong replicate trước khi suy luận.

Contrast định trước: CCA(rho) trừ Procrustes ở từng target × rho × K; mỗi rho khác mức tham chiếu trừ rho=.05 ở K=32 cho từng target; và hai contrast rho cực trị đồng chính tại Banking77/K=32. Artifact kết quả dự kiến có 4.050 dòng cell, 81 summary, 57 contrast ghép cặp và một dòng metadata. Chỉ công bố hash và điểm tổng hợp; không công bố văn bản, nhãn, embedding hay dự đoán từng câu.

### Giới hạn diễn giải

Đây là ước lượng độ nhạy với một hệ số regularization covariance cho một cặp encoder, một miền anchor và ba pool tiếng Anh. Nghiên cứu không tìm rho tối ưu, không chứng minh độ bền CCA tổng quát và không đo ích lợi tác vụ. Năm mức rho được cố định trước; rho=.05 là tham chiếu từ nghiên cứu trước. Kết quả do chủ dự án chạy, chưa phải tái lập độc lập. Anchor Banking77 và ứng viên cùng miền là các dòng rời nhau từ cùng pool test đã ghim.
