# CCA r=32 depends on covariance shrinkage in the Banking77 setting / CCA r=32 phụ thuộc regularization covariance trong thiết lập Banking77

## English

### Main result

The preregistered stability rule **failed**. On Banking77/E5/K=32, changing shrinkage from the reference `rho=0.05` to `rho=0.001` reduced CCA Top-1 by **25.219 percentage points [95% paired-bootstrap CI −27.641, −22.766]**. Raising it to `rho=1.0` changed the score by **+4.031 pp [ +1.828, +6.219 ]**; this interval extends beyond the registered ±5 pp equivalence band. The result therefore does not meet the planned robustness criterion.

At the same endpoint, Top-1 was **55.719%** at `rho=.001`, **80.938%** at `.05`, **86.734%** at `.25` and **84.969%** at `1.0`; the five-level range was **31.016 pp**. CCA remained above centered Procrustes at every rho, but this does not make its score insensitive to rho. This experiment measures sensitivity; it does not select a new production value.

### Frozen design

The protocol was committed before the outcome run. Across 50 replicates, five CCA maps were fit from the same 512 clean MiniLM/E5 anchor pairs sampled from Banking77, changing only `rho ∈ {.001, .01, .05, .25, 1.0}` in `C + rho*trace(C)/384*I`. Centered-forward Procrustes used those same anchors. Each replicate shared the target candidate IDs, capsule compositions and weights across all methods and rho values.

Candidates came from Banking77 (excluding the 512 calibration anchors), SST-2 validation and AG News test. The three text pools had zero pairwise exact-string overlap; labels were unused. Each condition used 256 candidates, K={16,32,48}, four capsule compositions and g4 NTP encode/decode with eight residual-refinement passes. CIs are 10,000 percentile bootstrap resamples of 50 replicate-level paired deltas, seed 20270102. Candidate subsets overlap across replicates, so the intervals are conditional on each fixed pool.

### K=32 scores

| Target | Centered forward | CCA .001 | CCA .01 | CCA .05 | CCA .25 | CCA 1.0 | Native E5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banking77 | 33.062% | 55.719% | 70.484% | 80.938% | 86.734% | 84.969% | 77.797% |
| SST-2 | 1.828% | 1.750% | 2.266% | 3.797% | 5.297% | 5.453% | 87.266% |
| AG News | 2.219% | 2.172% | 3.094% | 5.234% | 7.438% | 7.500% | 90.438% |

Banking77 CCA minus centered-forward at K=32 was +22.656 pp [19.781,25.578] for rho=.001; +37.422 [34.406,40.359] for .01; +47.875 [45.688,50.031] for .05; +53.672 [51.656,55.656] for .25; and +51.906 [49.828,53.922] for 1.0. All five contrasts were positive across their bootstrap CIs.

### Preregistered stability contrasts

| Contrast, Banking77/E5/K=32 | Paired Δ | 95% CI | Rule |
|---|---:|---:|---|
| rho .001 − rho .05 | −25.219 pp | [−27.641, −22.766] | Outside ±5 pp; fails |
| rho 1.0 − rho .05 | +4.031 pp | [+1.828, +6.219] | CI crosses +5 pp; fails |

Neither extreme comparison lies entirely inside the equivalence band, so shrinkage stability was not demonstrated. The low-rho contrast is clearly outside the band. The high-rho point estimate is within +5 pp, but its uncertainty interval crosses the boundary; that is insufficient for the preregistered equivalence claim.

### Domain and load pattern

The range across five rho values at K=32 was 31.016 pp on Banking77, 3.703 pp on SST-2 and 5.328 pp on AG News. Cross-domain accuracy remained low relative to native E5 even where stronger shrinkage raised CCA scores: at rho=1.0, SST-2 reached 5.453% and AG News 7.500%, compared with native E5 at 87.266% and 90.438%.

The rho sensitivity also varied with load. On Banking77, the CCA score range across rho was 9.281 pp at K=16, 31.016 pp at K=32 and 7.375 pp at K=48. On SST-2, the ranges were 7.625, 3.703 and 2.021 pp; on AG News, 13.062, 5.328 and 2.656 pp. These load-specific ranges are descriptive.

### Interpretation and limits

This result falsifies the narrow claim that the measured Banking77/K=32 CCA result is insensitive to the tested covariance-shrinkage coefficient. It does not invalidate the CCA formulation: all five settings beat centered Procrustes on Banking77 at K=32. It does show that the magnitude is materially dependent on rho, particularly at K=32. Different rho values also shifted the already low SST-2 and AG News scores, without bringing them close to native E5.

This is one MiniLM→E5 pair, one anchor domain and three pinned English text pools, measured by the project owner. It is codebook identity retrieval, not an intent/sentiment/news classifier, agent-utility test, external reproduction or general latent-state interoperability demonstration. Banking77 anchors and in-domain candidates are disjoint rows from the same pinned test pool. No rho was selected for deployment by this experiment.

### Reproduction and artifact

Locked protocol: [`cca_shrinkage_sensitivity_preregistration.md`](cca_shrinkage_sensitivity_preregistration.md). Runner: [`cca_shrinkage_sensitivity.py`](../benchmarks/cca_shrinkage_sensitivity.py). The JSONL contains 4,050 cells, 81 summaries, 57 paired contrasts and one metadata row, with no text, labels, embeddings or per-sentence predictions.

Result JSONL SHA-256: `a8fc3d1eeec9bdf86a61770d48692b069fa6f6b602f5540a31fee69c721af7c8`.

## Tiếng Việt

### Kết quả chính

Quy tắc ổn định đã đăng ký **không đạt**. Trên Banking77/E5/K=32, đổi shrinkage từ mức tham chiếu `rho=0.05` xuống `rho=0.001` làm Top-1 CCA giảm **25,219 điểm phần trăm [CI bootstrap ghép cặp 95% −27,641 đến −22,766]**. Tăng lên `rho=1.0` làm điểm tăng **+4,031 pp [ +1,828, +6,219 ]**; khoảng tin cậy vượt quá biên tương đương ±5 pp đã đăng ký. Vì vậy kết quả không đạt tiêu chí bền vững đã định trước.

Ở cùng endpoint, Top-1 là **55,719%** tại `rho=.001`, **80,938%** tại `.05`, **86,734%** tại `.25` và **84,969%** tại `1.0`; dải biến thiên của cả năm mức là **31,016 pp**. CCA vẫn cao hơn Procrustes thuận tại mọi rho, nhưng điều đó không có nghĩa điểm số ít nhạy với rho. Nghiên cứu này đo độ nhạy, không chọn giá trị mới để triển khai.

### Thiết kế cố định

Protocol được commit trước khi chạy kết quả. Trong 50 replicate, fit năm ánh xạ CCA từ cùng 512 anchor MiniLM/E5 sạch lấy từ Banking77; chỉ thay `rho ∈ {.001, .01, .05, .25, 1.0}` trong `C + rho*trace(C)/384*I`. Procrustes thuận có trừ trung bình dùng chính các anchor đó. Mỗi replicate dùng chung ID ứng viên, cấu hình capsule và trọng số giữa mọi phương pháp/rho.

Ứng viên lấy từ Banking77 (loại 512 anchor hiệu chỉnh), SST-2 validation và AG News test. Ba pool không có chuỗi chính xác trùng nhau theo cặp; không dùng nhãn. Mỗi điều kiện dùng 256 ứng viên, K={16,32,48}, bốn cấu hình capsule và NTP encode/decode g4 với tám lượt tinh chỉnh residual. CI là bootstrap percentile 10.000 lần từ 50 delta cấp replicate ghép cặp, seed 20270102. Tập con ứng viên chồng lấp giữa các replicate nên CI có điều kiện theo từng pool cố định.

### Điểm K=32

| Miền đích | Procrustes thuận | CCA .001 | CCA .01 | CCA .05 | CCA .25 | CCA 1.0 | E5 tự thân |
|---|---:|---:|---:|---:|---:|---:|---:|
| Banking77 | 33,062% | 55,719% | 70,484% | 80,938% | 86,734% | 84,969% | 77,797% |
| SST-2 | 1,828% | 1,750% | 2,266% | 3,797% | 5,297% | 5,453% | 87,266% |
| AG News | 2,219% | 2,172% | 3,094% | 5,234% | 7,438% | 7,500% | 90,438% |

Delta CCA trừ Procrustes ở Banking77/K=32 là +22,656 pp [19,781,25,578] tại rho=.001; +37,422 [34,406,40,359] tại .01; +47,875 [45,688,50,031] tại .05; +53,672 [51,656,55,656] tại .25; và +51,906 [49,828,53,922] tại 1.0. Cả năm contrast có CI bootstrap dương.

### Contrast ổn định đã đăng ký

| Contrast, Banking77/E5/K=32 | Delta ghép cặp | CI 95% | Quy tắc |
|---|---:|---:|---|
| rho .001 − rho .05 | −25,219 pp | [−27,641, −22,766] | Ngoài ±5 pp; không đạt |
| rho 1.0 − rho .05 | +4,031 pp | [+1,828, +6,219] | CI vượt +5 pp; không đạt |

Không contrast cực trị nào nằm hoàn toàn trong khoảng tương đương, nên chưa chứng minh được độ ổn định theo shrinkage. Contrast rho thấp nằm rõ ngoài biên. Ước lượng điểm rho cao nằm trong +5 pp, nhưng CI vượt ngưỡng; điều đó không đủ để tuyên bố tương đương theo protocol.

### Mẫu hình theo miền và tải

Dải năm mức rho tại K=32 là 31,016 pp trên Banking77, 3,703 pp trên SST-2 và 5,328 pp trên AG News. Độ chính xác chuyển miền vẫn thấp xa E5 tự thân dù shrinkage mạnh hơn nâng điểm CCA: tại rho=1.0, SST-2 đạt 5,453% và AG News 7,500%, trong khi E5 tự thân đạt 87,266% và 90,438%.

Độ nhạy rho cũng thay đổi theo tải. Trên Banking77, dải điểm CCA giữa các rho là 9,281 pp tại K=16, 31,016 pp tại K=32 và 7,375 pp tại K=48. Trên SST-2, các dải lần lượt là 7,625, 3,703 và 2,021 pp; trên AG News là 13,062, 5,328 và 2,656 pp. Các dải theo tải này mang tính mô tả.

### Diễn giải và giới hạn

Kết quả bác bỏ nhận định hẹp rằng điểm CCA đã đo trên Banking77/K=32 không nhạy với hệ số shrinkage được thử. Điều đó không phủ nhận công thức CCA: cả năm thiết lập đều hơn Procrustes trên Banking77 tại K=32. Kết quả cho thấy độ lớn phụ thuộc đáng kể vào rho, nhất là tại K=32. Các mức rho cũng làm thay đổi điểm SST-2/AG News vốn đã thấp, nhưng không đưa chúng gần E5 tự thân.

Đây là một cặp MiniLM→E5, một miền anchor và ba pool tiếng Anh đã ghim, do chủ dự án chạy. Endpoint là truy hồi danh tính codebook, không phải bộ phân loại ý định/cảm xúc/tin tức, kiểm tra ích lợi agent, tái lập bên ngoài hay chứng minh tương tác latent tổng quát. Anchor Banking77 và ứng viên cùng miền là các dòng rời nhau trong cùng pool test đã ghim. Nghiên cứu này không chọn rho để triển khai.

### Tái lập và artifact

Protocol đã khóa: [`cca_shrinkage_sensitivity_preregistration.md`](cca_shrinkage_sensitivity_preregistration.md). Runner: [`cca_shrinkage_sensitivity.py`](../benchmarks/cca_shrinkage_sensitivity.py). JSONL có 4.050 cell, 81 summary, 57 contrast ghép cặp và một dòng metadata; không chứa văn bản, nhãn, embedding hay dự đoán từng câu.

SHA-256 JSONL kết quả: `a8fc3d1eeec9bdf86a61770d48692b069fa6f6b602f5540a31fee69c721af7c8`.
