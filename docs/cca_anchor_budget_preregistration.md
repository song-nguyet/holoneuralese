# How many paired anchors does rank-32 CCA need? / CCA hạng 32 cần bao nhiêu anchor ghép cặp?

**Protocol locked 2027-01-02 before capsule outcomes for this anchor-budget study are computed.** The pinned pools and embeddings existed from earlier project work. This is a new sample-complexity analysis, not independent replication.

## Question and primary decision

How does rank-32 CCA retrieval change as the number of paired Banking77 calibration anchors grows, and how does it compare with centered-forward Procrustes at equal anchor counts? The primary endpoint is Banking77/E5/K=32/g4 at **256 anchors**. The primary contrast is CCA r=32 minus centered-forward Procrustes, paired by replicate. Directional evidence requires the percentile-bootstrap 95% CI lower bound above zero; the prespecified material gain is at least +5 percentage points. Report the estimate and interval; do not change the endpoint based on the anchor-count curve. All other anchor counts, targets, loads and the comparison with the 512-anchor reference are secondary/descriptive.

## Frozen pools and encoders

- Banking77 test: `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`, 3,080 unique texts, ordered length-prefixed UTF-8 SHA-256 `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`.
- SST-2 validation: `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`, 872 texts, hash `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`.
- AG News test: `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`, 7,600 texts, hash `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
- All three pools have zero pairwise exact-string overlap. Labels are not loaded or used.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. Vectors are 384-dimensional, finite and L2-normalized. Input NPZ hashes are recorded in metadata.

## Nested anchors and fixed candidates

Use 50 replicates. For replicate `r`, generate one permutation of Banking77 with `anchor_seed = 30310057 + 1000037*r`. The first 1,024 rows are the maximum anchor pool; anchor sets of 64, 128, 256, 512 and 1,024 are nested prefixes of that single permutation. Fit maps separately at each prefix. Shrinkage is fixed at `rho=.05`; CCA rank is fixed at 32. No target candidate or label enters map fitting or hyperparameter choice.

For each replicate and target pool, sample 256 candidates once and reuse the same IDs for all five anchor counts and both mapped methods. For Banking77 candidates, exclude the entire first 1,024-row maximum anchor pool, so they are outside every nested fit. SST-2 and AG News candidates come from their full pools after checking exact-string disjointness. Candidate seed is `31310061 + 1048583*r + 1009*target_index`, with Banking77=0, SST-2=1, AG News=2.

Conditions are MiniLM self-space, E5 self-space, unaligned MiniLM against E5 candidates, centered-forward Procrustes at each anchor count and CCA r=32 at each anchor count. All conditions use K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), namespace seed 2026, g4 NTP encode/decode and `decode_all_residual(..., refine_passes=8)`. No extra wire-precision sweep is planned.

Capsule seed: `32310067 + 65539*r`. Bootstrap 50 replicate-level paired deltas with 10,000 percentile resamples, seed 20270102. Candidate subsets overlap across replicates, so intervals are conditional on the fixed target pools; average the four capsules within a replicate before inference.

Prespecified contrasts: CCA minus centered-forward for all target × anchor-count × K cells; and each CCA anchor count other than 512 minus the 512-anchor CCA at K=32 for each target. Planned artifact: 5,850 cell rows, 117 summaries, 57 paired contrasts and one metadata row. Publish aggregate measurements and hashes only, without source texts, labels, embeddings or per-sentence predictions.

## Interpretation limits

This measures sample-size behavior for one MiniLM→E5 pair with anchors from Banking77. The Banking77 candidates are disjoint rows but share the same pinned test pool as calibration; cross-domain targets use existing English pools. This is not independent replication, model-family generalization, downstream task utility or general latent interoperability. The observed anchor-count curve is conditional on these fixed encoders, datasets, candidate procedure and implementation.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-02 trước khi tính kết quả capsule của nghiên cứu ngân sách anchor này.** Pool và embedding đã ghim có từ nghiên cứu trước. Đây là phân tích độ phức tạp mẫu mới, không phải tái lập độc lập.

### Câu hỏi và tiêu chí chính

Truy hồi của CCA hạng 32 thay đổi ra sao khi tăng số anchor Banking77 ghép cặp, và so với Procrustes thuận có trừ trung bình ở cùng số anchor như thế nào? Endpoint chính là Banking77/E5/K=32/g4 tại **256 anchor**. Contrast chính là CCA r=32 trừ Procrustes, ghép cặp theo replicate. Bằng chứng cùng chiều yêu cầu cận dưới CI bootstrap percentile 95% lớn hơn 0; mức tăng thực tiễn đăng ký trước là ít nhất +5 điểm phần trăm. Báo cáo ước lượng và CI, không đổi endpoint theo đường cong anchor. Các số anchor, target, tải và so sánh với mốc 512 anchor khác chỉ là phụ/mô tả.

### Pool và encoder cố định

Ba pool đã ghim gồm Banking77 test (3.080 câu), SST-2 validation (872 câu) và AG News test (7.600 câu); hash văn bản có thứ tự được ghi ở phần tiếng Anh. Ba pool không có chuỗi chính xác trùng nhau theo từng cặp. Không tải hoặc sử dụng nhãn. Sender là MiniLM-L6-v2, receiver là E5-small-v2 theo đúng revision nêu trên. Vector 384 chiều, hữu hạn, chuẩn hóa L2; hash NPZ nằm trong metadata.

### Anchor lồng nhau và ứng viên cố định

Chạy 50 replicate. Với replicate `r`, tạo một hoán vị Banking77 theo `anchor_seed = 30310057 + 1000037*r`. 1.024 dòng đầu là pool anchor tối đa; các tập 64, 128, 256, 512 và 1.024 anchor là prefix lồng nhau của cùng hoán vị. Fit ánh xạ riêng cho từng prefix. Shrinkage cố định `rho=.05`, CCA rank cố định 32. Không ứng viên hay nhãn miền đích nào tham gia fit hoặc chọn hyperparameter.

Với mỗi replicate/miền đích, lấy 256 ứng viên một lần rồi dùng chung ID cho cả năm mức anchor và hai phương pháp ánh xạ. Ứng viên Banking77 loại toàn bộ pool anchor tối đa 1.024 dòng, nên nằm ngoài mọi lần fit lồng nhau. Ứng viên SST-2/AG News lấy từ toàn pool sau khi kiểm tra không trùng chuỗi chính xác. Seed ứng viên là `31310061 + 1048583*r + 1009*target_index`, trong đó Banking77=0, SST-2=1, AG News=2.

Điều kiện gồm MiniLM tự thân, E5 tự thân, MiniLM chưa căn chỉnh đối chiếu ứng viên E5, Procrustes thuận ở từng số anchor và CCA r=32 ở từng số anchor. Mọi điều kiện dùng K={16,32,48}, bốn cấu hình capsule mỗi replicate/mức tải, trọng số U(0.5,1.0), namespace seed 2026, g4 NTP encode/decode và `decode_all_residual(..., refine_passes=8)`. Không chạy thêm sweep độ chính xác wire.

Seed capsule: `32310067 + 65539*r`. Bootstrap 50 delta cấp replicate ghép cặp bằng 10.000 lần lấy mẫu percentile, seed 20270102. Tập ứng viên chồng lấp giữa replicate nên CI có điều kiện theo pool đích cố định; lấy trung bình bốn capsule trong một replicate trước khi suy luận.

Contrast định trước: CCA trừ Procrustes ở mọi tổ hợp target × số anchor × K; và từng số anchor CCA khác 512 trừ CCA 512 anchor tại K=32 ở từng target. Artifact dự kiến gồm 5.850 dòng cell, 117 summary, 57 contrast ghép cặp và một dòng metadata. Chỉ công bố số liệu tổng hợp và hash; không đưa văn bản, nhãn, embedding hay dự đoán từng câu lên repo.

### Giới hạn diễn giải

Đây là phép đo sample-size cho một cặp MiniLM→E5, anchor lấy từ Banking77. Ứng viên Banking77 là các dòng rời nhau nhưng cùng một pool test đã ghim với hiệu chỉnh; target khác miền dùng pool tiếng Anh sẵn có. Đây không phải tái lập độc lập, khái quát sang họ model, ích lợi tác vụ downstream hay tương tác latent tổng quát. Đường cong anchor chỉ có điều kiện theo encoder, dữ liệu, cách lấy ứng viên và triển khai đã đo.
