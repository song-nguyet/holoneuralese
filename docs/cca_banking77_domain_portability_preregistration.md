# Portability of a Banking77-fitted rank-32 CCA adapter / Khả năng chuyển miền của CCA hạng 32 fit trên Banking77

**Protocol locked 2027-01-01 before this study's capsule outcomes are computed.** The embeddings and text pools already existed, and SST-2 appeared in earlier HoloNeuralese experiments. This is a new source-to-target mapping evaluation, not an entirely unseen dataset or an independent replication.

## Question and decision rule

Can one rank-32 CCA map fitted only on Banking77 paired anchors preserve cross-model codebook identity when it is frozen and applied to target candidates from another domain? The primary cell is the Banking77-fitted MiniLM→E5 map applied to the SST-2 validation pool at K=32 and g4. The primary contrast is CCA r=32 minus centered-forward Procrustes, paired by replicate. A gain of at least +5 percentage points is the prespecified material threshold; the percentile-bootstrap 95% CI is reported. Directional evidence requires the CI lower bound above zero; material support also requires a point estimate of at least +5 pp. CCA versus E5 self-space is a secondary comparison with a −5 pp non-inferiority margin, considered met only if its CI lower bound is above −5 pp. The other target/domain pairs are descriptive transfer checks and cannot replace the primary endpoint.

## Frozen data and encoders

- **Training/source domain:** `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`, 3,080 exact-unique texts; ordered length-prefixed UTF-8 SHA-256 `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`. Labels are unused.
- **Targets:** Banking77 itself (candidate rows outside that replicate's 512 anchors), `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation` (872 texts; ordered text hash `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`), and `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test` (7,600 texts; ordered text hash `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`). Exact-string overlaps of the full SST-2 and AG News pools with Banking77 are both zero. Labels are not read or used.
- **Encoders:** `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`; `onnx-community/bge-small-en-v1.5-ONNX@4a9a46c7b88fa408e650a571a1800243f26309bd`. Vectors are dimension 384, finite, L2-normalized. Exact input NPZ SHA-256 values are recorded in the result metadata.
- Publish only hashes, aggregate metrics and per-replicate aggregate capsule scores. Do not publish text, labels, embeddings or sentence-level predictions.

## Fit, transfer and controls

Each of 50 replicates permutes Banking77 with `15300041 + 1000003*r`; its first 512 rows are the only paired observations used to fit either adapter. Fit MiniLM→E5 and MiniLM→BGE adapters independently on those same Banking77 rows. The maps are then frozen. Banking77 evaluation candidates are sampled only from rows outside the anchor set; SST-2 and AG News candidates are sampled from their full pools after exact-text exclusion against all Banking77 training texts. No target-domain rows or labels enter map fitting, rank choice or other tuning. No exact training/evaluation strings are shared across the cross-domain pairs.

The five conditions use the same target candidate IDs, role draws and weights: MiniLM self-space; receiver self-space; unaligned MiniLM sender against receiver codebook; centered-forward orthogonal Procrustes fit on Banking77; and rank-32 paired CCA fit on Banking77. For CCA, compute paired anchor means and regularized covariances `C + 0.05*trace(C)/384*I`, use QR-reduced SVD with deterministic nullspace completion, project each side to its first 32 fitted canonical axes, zero-pad to 384 and L2-normalize. This is a frozen linear projection experiment; it does not claim the adapter learns semantic equivalence or downstream task competence.

Prespecified target pairs are MiniLM→E5 on Banking77, SST-2 and AG News; MiniLM→BGE on Banking77 and AG News. There are 50 replicates, 256 candidate items per replicate, K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), and role namespace seed 2026. All cells use g4. Only the primary SST-2/E5/K=32 cell additionally runs f16 and i4 for all five conditions.

Each score uses the NTP encode/decode path and `decode_all_residual(..., refine_passes=8)`. Report capsule Top-1, direct fp16-vector Top-1, paired cosine, frame bytes and decode time. Bootstrap paired replicate deltas with 10,000 percentile resamples and seed 20270102. The reported uncertainty is conditional on each fixed candidate pool; replicate subsets overlap and the four capsule compositions per replicate are not treated as independent observations.

Planned output: 4,250 cell rows, 85 summaries, 45 paired contrasts, and one metadata record. The primary statistic is the mean of the 50 replicate-level SST-2/E5/K=32 g4 capsule Top-1 deltas, CCA r=32 minus centered-forward Procrustes.

## Interpretation limits

Banking77 is the only map-training domain. The same encoder checkpoints are used in training and evaluation, so this tests domain transfer of a fitted cross-encoder adapter, not model-family or checkpoint generalization. SST-2 has appeared in prior project studies; its presence here is not independent replication. The endpoint is synthetic codebook identity recovery over natural-text embeddings, not sentiment, news, banking intent, agent utility or natural-language understanding. Results remain owner-run and conditional on the pinned datasets, checkpoints, candidate procedure and capsule implementation. A positive result supports only the measured transfer settings; a null or negative result limits portability of this adapter.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-01 trước khi tính kết quả capsule của nghiên cứu này.** Embedding và pool văn bản đã tồn tại; SST-2 từng được dùng trong nghiên cứu trước của dự án. Đây là phép đánh giá mới cho ánh xạ nguồn–đích, không phải bộ dữ liệu hoàn toàn chưa từng thấy hay tái lập độc lập.

### Câu hỏi và quy tắc kết luận

Một ánh xạ CCA hạng 32 chỉ fit trên anchor Banking77 có giữ được khả năng tìm đúng codebook khi đóng băng rồi áp dụng cho miền khác không? Ô chính là ánh xạ MiniLM→E5 fit trên Banking77, áp dụng lên pool SST-2 validation tại K=32 và g4. Đối chiếu chính là CCA r=32 trừ Procrustes thuận có trừ trung bình, ghép cặp theo replicate. Mức tăng có ý nghĩa thực tiễn được đăng ký trước là ít nhất +5 điểm phần trăm; báo cáo CI bootstrap percentile 95%. Bằng chứng cùng chiều yêu cầu cận dưới CI lớn hơn 0; hỗ trợ có ý nghĩa thực tiễn còn yêu cầu ước lượng điểm ít nhất +5 pp. Kiểm tra CCA so với E5 tự thân là phụ, biên không kém hơn −5 pp được xem là đạt khi cận dưới CI lớn hơn −5 pp. Các cặp miền khác chỉ mang tính mô tả và không thay thế endpoint chính.

### Dữ liệu và encoder cố định

Nguồn fit là test split Banking77 đã ghim phiên bản, gồm 3.080 câu duy nhất; hash văn bản có thứ tự được ghi phía trên. Các miền đích gồm Banking77 (chỉ lấy ứng viên ngoài 512 anchor của replicate), SST-2 validation (872 câu) và AG News test (7.600 câu). Pool SST-2 và AG News không có chuỗi trùng chính xác nào với toàn bộ Banking77. Không đọc hoặc dùng nhãn. Ba checkpoint MiniLM, E5 và BGE, cùng phiên bản, chiều vector 384 và hash từng file NPZ, được ghi trong metadata kết quả. Chỉ công bố hash, số liệu tổng hợp và điểm capsule tổng hợp theo replicate; không đẩy văn bản, nhãn, embedding hay dự đoán từng câu lên Git.

### Cách fit, chuyển miền và đối chứng

Mỗi trong 50 replicate hoán vị Banking77 theo seed `15300041 + 1000003*r`; 512 dòng đầu là toàn bộ dữ liệu cặp dùng để fit hai bộ chuyển MiniLM→E5 và MiniLM→BGE. Sau đó đóng băng ánh xạ. Ứng viên Banking77 nằm ngoài anchor; ứng viên SST-2/AG News được lấy từ pool tương ứng sau khi loại chuỗi trùng chính xác với toàn bộ văn bản Banking77. Không dùng hàng hay nhãn miền đích để fit, chọn hạng hoặc tinh chỉnh.

Năm điều kiện dùng chung ID ứng viên, vai trò và trọng số: MiniLM tự thân; receiver tự thân; MiniLM chưa căn chỉnh đối chiếu codebook receiver; Procrustes thuận đã fit trên Banking77; và CCA cặp hạng 32 đã fit trên Banking77. CCA dùng trung bình cặp, covariance regularization `C + 0.05*trace(C)/384*I`, QR-reduced SVD cùng phần bù nullspace xác định; chiếu hai phía lên 32 trục canonical đã fit, đệm 0 về chiều 384 rồi chuẩn hóa L2. Đây là thử nghiệm chiếu tuyến tính đã đóng băng, không chứng minh tương đương ngữ nghĩa hay năng lực tác vụ.

Các cặp đã định trước là MiniLM→E5 trên Banking77, SST-2, AG News; MiniLM→BGE trên Banking77 và AG News. Mỗi cặp có 50 replicate, 256 ứng viên, K={16,32,48}, bốn capsule mỗi replicate/mức tải, trọng số U(0.5,1.0), seed namespace 2026. Toàn bộ grid dùng g4; riêng ô chính SST-2/E5/K=32 chạy thêm f16 và i4 cho cả năm điều kiện.

Mỗi điểm số đi qua NTP encode/decode thật và `decode_all_residual(..., refine_passes=8)`. Báo cáo Top-1 capsule, Top-1 vector trực tiếp fp16, cosine cặp, byte frame và thời gian decode. Bootstrap delta ghép cặp theo replicate với 10.000 lần lấy mẫu, seed 20270102. Độ bất định có điều kiện trên từng pool ứng viên cố định; các replicate dùng tập con chồng lấp và bốn capsule trong một replicate không được coi là quan sát độc lập.

Dự kiến artifact gồm 4.250 dòng cell, 85 summary, 45 contrast ghép cặp và một dòng metadata. Thống kê chính là trung bình 50 delta Top-1 cấp replicate ở SST-2/E5/K=32/g4, CCA r=32 trừ Procrustes thuận có trừ trung bình.

### Giới hạn diễn giải

Banking77 là miền duy nhất dùng để fit. Cùng checkpoint encoder xuất hiện ở cả fit và đánh giá, nên đây là kiểm tra chuyển miền của adapter cross-encoder đã fit, không phải khái quát sang họ model hay checkpoint khác. SST-2 từng xuất hiện trong nghiên cứu dự án nên kết quả này không phải tái lập độc lập. Endpoint là tìm danh tính codebook tổng hợp trên embedding của văn bản tự nhiên, không phải phân loại cảm xúc/tin tức/ý định ngân hàng, ích lợi agent hay hiểu ngôn ngữ. Kết quả do chủ dự án chạy và có điều kiện theo dữ liệu, checkpoint, cách lấy ứng viên và triển khai capsule đã ghim. Kết quả dương chỉ ủng hộ các cấu hình đo được; kết quả bằng không hoặc âm sẽ giới hạn khả năng chuyển miền của adapter này.
