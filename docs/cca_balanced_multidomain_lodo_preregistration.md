# Balanced multi-domain anchor transfer: leave one domain out / Anchor đa miền cân bằng: giữ lại một miền để đánh giá

**Protocol locked 2027-01-02 before capsule outcomes for this study are computed.** The three text/embedding pools existed and were used in earlier project work. This is a new leave-one-domain-out map-fitting design, not an independent external replication.

## Question and primary decision

Does fitting a rank-32 MiniLM→E5 adapter on a balanced mixture of two text domains improve codebook identity recovery on a third, entirely held-out domain, compared with fitting separate 512-anchor adapters on either source domain? The primary fold holds out SST-2 and fits maps on Banking77 and AG News. At SST-2/E5/K=32/g4, compare balanced-mixture CCA r=32 with the arithmetic mean of the two single-source CCA scores, paired within each replicate. The registered material-gain threshold is +5 percentage points; directional evidence requires the paired bootstrap CI lower bound above zero, and material support also requires a point estimate of at least +5 pp. The prespecified secondary checks are balanced-mixture CCA versus balanced-mixture centered-forward Procrustes and versus E5 self-space (−5 pp non-inferiority margin; CI lower bound must exceed −5 pp to pass). All other folds, loads, contrasts and precision settings are descriptive and cannot replace the primary decision.

## Frozen datasets, models and domain holdout

- `PolyAI/banking77@1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/default/test`: 3,080 texts, ordered length-prefixed UTF-8 SHA-256 `d547f60bc71b26cf0415c6353b2bf552db8cadaac1bbf2b92a2f83cf7c0fa5df`.
- `nyu-mll/glue@bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/validation`: 872 texts, hash `848a3e3a51745539c1877d5bb52c82532b7b0967d8369374e92bb91dbc0565f6`.
- `fancyzhx/ag_news@eb185aade064a813bc0b7f42de02595523103ca4/default/test`: 7,600 texts, hash `2f39f39861682aa9e1fccdb8f2d1db8f052c10390f357b9db9492bfa5bbeb1a3`.
- The three full pools have zero pairwise exact-string intersections. No labels are loaded or used.
- Sender: `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Receiver: `intfloat/e5-small-v2@ffb93f3bd4047442299a41ebb6fa998a38507c52`. All vectors are 384-dimensional, finite and L2-normalized. Exact input NPZ SHA-256 values are recorded in result metadata.
- Fixed folds and ordered source domains: (1) held-out SST-2, sources Banking77 then AG News; (2) held-out AG News, sources Banking77 then SST-2; (3) held-out Banking77, sources SST-2 then AG News. No held-out-domain row or label may enter adapter fitting or rank selection.

## Anchor regimes, candidate selection and methods

Each fold/replicate fits three map regimes, each with exactly 512 paired anchors: 512 from source A only; 512 from source B only; and a balanced mixture of 256 from source A plus 256 from source B. Source anchors are sampled without replacement using deterministic domain- and regime-specific permutations. Because the three text pools have zero exact overlap, the held-out candidate pool is text-disjoint from every anchor domain. Draw 256 target candidates per replicate from the full held-out pool using the frozen candidate seed. Candidate IDs, role choices and weights are shared across all map regimes and methods within a fold/replicate.

For each regime, fit centered-forward orthogonal Procrustes and rank-32 paired CCA on the selected anchors only. CCA uses paired means and regularized covariance `C + 0.05*trace(C)/384*I`, QR-reduced SVD with deterministic nullspace completion, first 32 fitted canonical axes, zero-padding to 384 and L2 normalization. Additional controls are MiniLM self-space, E5 self-space and unaligned MiniLM against E5 candidates. The same frozen maps are applied to every candidate vector in the held-out domain. Rank 32 is fixed from earlier work; this study does not retune it.

There are 50 replicates, 256 candidates, K={16,32,48}, four capsule compositions per replicate/load, weights U(0.5,1.0), and role namespace seed 2026. All cells use g4. Only the primary SST-2 fold at K=32 additionally runs f16 and i4 for all nine conditions (three native controls and two methods for each of three anchor regimes). Actual NTP encode/decode and `decode_all_residual(..., refine_passes=8)` are used. Record capsule Top-1, direct fp16-vector Top-1, paired cosine, frame bytes and decode time.

Per-replicate primary delta is `balanced_mix_cca_r32 - 0.5*(single_source_A_cca_r32 + single_source_B_cca_r32)` for the same SST-2 candidates and capsule draws. Also report paired balanced-mixture CCA minus balanced-mixture Procrustes, and balanced-mixture CCA minus each single-source CCA. Bootstrap replicate-level deltas with 10,000 percentile resamples, seed 20270102. Subsets overlap across replicates; CIs are conditional on each fixed target pool, and the four capsules within a replicate are averaged before inference.

Replicates are indexed 0–49. Dataset indices are Banking77=0, SST-2=1, AG News=2; fold indices follow the order listed above. For domain `d` and fit regime `q`, anchor permutation seed is `20310011 + 1000033*r + 1009*fold_index + 97*q + 13*d`, where q is 0 for source A only, 1 for source B only, 2 for balanced mix. Candidate seed is `21310013 + 1048583*r + 1009*fold_index`. Capsule selection seed is `22310017 + 65537*r`.

Planned artifact: 4,950 per-replicate cells, 99 summaries, 47 paired contrasts and one metadata row. Publish hashes, aggregate results and per-replicate aggregate capsule scores only; do not publish texts, labels, embeddings or per-sentence predictions.

## Interpretation limits

The primary fold tests held-out-domain transfer from two other natural-text domains, but reuses encoder checkpoints and pools already examined in prior owner-run work. It is not independent replication or unseen-model generalization. The endpoint is codebook identity recovery over natural-text embeddings, not sentiment/news/banking classification, natural-language understanding, agent utility or arbitrary LLM hidden-state exchange. A gain over single-source adapters would support this balanced anchor design only for the measured models and domains; failure would reject that practical claim in the primary setting.

## Tiếng Việt

**Protocol được khóa ngày 2027-01-02 trước khi tính kết quả capsule của nghiên cứu này.** Ba pool văn bản/embedding đã tồn tại và được dùng trong nghiên cứu trước của dự án. Đây là thiết kế fit ánh xạ mới theo kiểu giữ lại một miền, không phải tái lập độc lập bên ngoài.

### Câu hỏi và tiêu chí chính

Fit adapter MiniLM→E5 hạng 32 trên hỗn hợp cân bằng của hai miền có cải thiện truy hồi danh tính codebook ở miền thứ ba bị giữ ngoài hoàn toàn không, so với hai adapter riêng lẻ mỗi cái fit trên 512 anchor của một miền? Fold chính giữ SST-2 làm miền đích, fit trên Banking77 và AG News. Tại SST-2/E5/K=32/g4, so CCA r=32 fit hỗn hợp với trung bình số học của hai điểm CCA fit đơn miền, ghép cặp theo replicate. Ngưỡng tăng thực tiễn đăng ký trước là +5 điểm phần trăm; bằng chứng cùng chiều yêu cầu cận dưới CI bootstrap ghép cặp lớn hơn 0, và hỗ trợ thực tiễn còn cần ước lượng điểm ít nhất +5 pp. Hai kiểm tra phụ đã định trước là CCA hỗn hợp so với Procrustes thuận hỗn hợp và so với E5 tự thân (biên không kém hơn −5 pp; chỉ đạt nếu cận dưới CI lớn hơn −5 pp). Các fold, mức tải, contrast và độ chính xác khác chỉ mang tính mô tả, không thay thế quyết định chính.

### Dữ liệu, model và miền giữ ngoài

Ba pool đã ghim là Banking77 test (3.080 câu), SST-2 validation (872 câu) và AG News test (7.600 câu); hash văn bản có thứ tự được ghi ở phần tiếng Anh. Ba pool không có chuỗi chính xác nào trùng nhau theo từng cặp. Không tải hoặc sử dụng nhãn. Sender là MiniLM-L6-v2 và receiver là E5-small-v2 theo đúng revision đã ghi ở trên; vector 384 chiều, hữu hạn, chuẩn hóa L2. Hash SHA-256 chính xác của các file NPZ nằm trong metadata kết quả.

Ba fold cố định, theo thứ tự miền nguồn: (1) giữ SST-2, nguồn Banking77 rồi AG News; (2) giữ AG News, nguồn Banking77 rồi SST-2; (3) giữ Banking77, nguồn SST-2 rồi AG News. Không hàng hay nhãn nào của miền đích được dùng để fit ánh xạ hoặc chọn hạng.

### Anchor, ứng viên và phương pháp

Mỗi fold/replicate fit ba cấu hình ánh xạ, mỗi cấu hình có đúng 512 cặp anchor: 512 từ miền nguồn A; 512 từ miền nguồn B; và hỗn hợp cân bằng 256 từ A cộng 256 từ B. Anchor nguồn được lấy không hoàn lại bằng hoán vị tất định riêng theo miền và cấu hình. Vì ba pool không trùng chuỗi, pool ứng viên đích không trùng văn bản với bất kỳ miền anchor nào. Mỗi replicate lấy 256 ứng viên từ toàn bộ miền đích theo seed cố định. ID ứng viên, vai trò và trọng số được chia sẻ giữa mọi cấu hình fit/phương pháp trong cùng fold/replicate.

Với từng cấu hình, fit Procrustes trực giao thuận có trừ trung bình và CCA cặp hạng 32 chỉ trên anchor đã chọn. CCA dùng trung bình cặp và covariance regularization `C + 0.05*trace(C)/384*I`, QR-reduced SVD cùng bù nullspace xác định; giữ 32 trục canonical, đệm 0 về chiều 384 và chuẩn hóa L2. Đối chứng thêm gồm MiniLM tự thân, E5 tự thân và MiniLM chưa căn chỉnh đối chiếu ứng viên E5. Ánh xạ đã đóng băng được áp dụng lên mọi vector ứng viên trong miền đích. Hạng 32 được cố định từ nghiên cứu trước, không tinh chỉnh trong thí nghiệm này.

Có 50 replicate, 256 ứng viên, K={16,32,48}, bốn cấu hình capsule mỗi replicate/mức tải, trọng số U(0.5,1.0), seed namespace 2026. Toàn bộ cell dùng g4. Chỉ fold SST-2 chính tại K=32 chạy thêm f16 và i4 cho cả chín điều kiện (ba baseline tự thân và hai phương pháp cho mỗi trong ba cấu hình anchor). Mỗi lượt dùng NTP encode/decode thật và `decode_all_residual(..., refine_passes=8)`. Ghi Top-1 capsule, Top-1 vector trực tiếp fp16, cosine cặp, byte frame và thời gian decode.

Delta chính cấp replicate là `CCA_r32_hỗn_hợp - 0.5*(CCA_r32_đơn_miền_A + CCA_r32_đơn_miền_B)` trên cùng ứng viên SST-2 và cùng cấu hình capsule. Báo cáo thêm CCA hỗn hợp trừ Procrustes hỗn hợp và CCA hỗn hợp trừ từng CCA đơn miền. Bootstrap delta cấp replicate bằng 10.000 mẫu percentile, seed 20270102. Các tập con chồng lấp giữa replicate; CI có điều kiện theo pool đích cố định, bốn capsule mỗi replicate được lấy trung bình trước khi suy luận.

Replicate đánh số 0–49. Chỉ số dataset là Banking77=0, SST-2=1, AG News=2; chỉ số fold theo đúng thứ tự đã nêu. Seed hoán vị anchor theo miền `d` và cấu hình fit `q` là `20310011 + 1000033*r + 1009*fold_index + 97*q + 13*d`, trong đó q=0 cho nguồn A, q=1 cho nguồn B, q=2 cho hỗn hợp. Seed lấy ứng viên là `21310013 + 1048583*r + 1009*fold_index`. Seed chọn capsule là `22310017 + 65537*r`.

Artifact dự kiến: 4.950 dòng cell, 99 summary, 47 contrast ghép cặp và một dòng metadata. Chỉ công bố hash, số liệu tổng hợp và điểm capsule tổng hợp theo replicate; không công bố văn bản, nhãn, embedding hay dự đoán từng câu.

### Giới hạn diễn giải

Fold chính kiểm tra chuyển miền khi fit trên hai miền văn bản tự nhiên khác, nhưng vẫn dùng checkpoint encoder và pool từng xuất hiện trong nghiên cứu trước do chủ dự án chạy. Đây không phải tái lập độc lập hay khái quát sang model chưa thấy. Endpoint là truy hồi danh tính codebook trên embedding văn bản tự nhiên, không phải phân loại cảm xúc/tin tức/ngân hàng, hiểu ngôn ngữ, ích lợi agent hay trao đổi hidden state tùy ý giữa LLM. Nếu tăng so với adapter đơn miền, kết quả chỉ ủng hộ thiết kế anchor cân bằng này trên model và miền đã đo; nếu không, kết quả bác bỏ tuyên bố thực tiễn đó trong cấu hình chính.
