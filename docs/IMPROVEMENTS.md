# Thí nghiệm cải tiến đa hướng cho mô hình ML truyền thống trên Dreaddit (05/12/2026)

Chiến dịch thử nghiệm có kiểm soát (3 nhánh tuần tự, 26 cấu hình mới) đánh giá các phương pháp cải thiện mô hình Machine Learning truyền thống được tổng kết từ [báo cáo tổng quan tài liệu](traditional_ml_sentiment_emotion_research.md), đặt trên **cùng một khung chia tập không rò rỉ dữ liệu** của dự án: chỉ mở `dreaddit-train.csv`, loại 4 đoạn trùng nhóm với B, giữ nguyên 2.042 đoạn A (5 fold theo nhóm bài), 503 đoạn `anxiety`, 289 đoạn `assistance` (trong đó 105 đoạn Stress và 184 đoạn Non-stress) và 10 cặp hành vi. Tập test chính thức 715 dòng không bao giờ được mở (`official_test_scored = false`), mô hình demo `model/stress_model.joblib` (SHA-256 `222e0a0a620c9d773afad1179dfb99e198838a99810951543f3a7eadeb5b87ed`) giữ nguyên không đổi, và mọi ứng viên chỉ nhận văn bản thô (`text`) khi suy luận.

> **Tóm tắt kết quả nổi bật:** Cả hai nhánh có sử dụng biểu diễn dày đóng băng đều vượt qua mốc phát triển trước đó (`mean_lr`: Macro-F1 `0,7548 / 0,7323 / 0,7873`, `86/105` TP và `40` FP tại `assistance`) một cách toàn diện trên cả 3 miền, đạt ngưỡng recall `>= 84/105` và giảm mạnh số ca báo nhầm. Cụ thể: (1) dùng đúng MiniLM cũ `1110a243`, mô hình cây `M4_gbdt_dense` đạt `WIN*` ngay tại ngưỡng cố định `0,350` (`0,7595 / 0,7385 / 0,8092`, `84/105` TP, `31` FP); (2) khi bổ sung hai encoder mã nguồn mở đóng băng `BAAI/bge-small-en-v1.5` và `SamLowe/roberta-base-go_emotions-onnx`, ngay cả một đầu Logistic Regression đơn lẻ `E4_bge_goemo_fusion_lr` đã đạt **`0,8048 / 0,8107 / 0,8272`** (`86/105` TP, `28` FP, **`9/10` cặp hành vi**), còn tổ hợp đa dạng **`E10_tri_view_logit`** đạt **`0,8063 / 0,7982 / 0,8448`** (`87/105` TP, **`24` FP** — giảm 40% báo nhầm so với `mean_lr`, với khoảng tin cậy bootstrap 95% chênh lệch Macro-F1 đều dương hoàn toàn trên cả 3 miền).

---

## 1. Bảng đối chiếu tổng hợp các ứng viên thắng (Strict Win Gate)

Điều kiện thắng nghiêm ngặt (`WIN*`) yêu cầu đồng thời: (a) Macro-F1 **vượt `mean_lr` trên cả 3 miền** (`A`, `anxiety`, `assistance`), (b) tìm được **`>= 84/105` đoạn Stress** tại `assistance` (recall >= 80%), (c) đạt đủ 5 kiểm tra chất lượng `pilot.passes` trên từng miền (`min_per_class >= 30`, `recall_1 >= 0,80`, `precision_1 >= 0,55`, `ECE₅ <= 0,10`, `Brier < prior`), và (d) giảm số báo nhầm `assistance FP < 40`.

| Nhánh & Mô hình | Ngưỡng `t_B` | Macro-F1 A | Macro-F1 `anxiety` | Macro-F1 `assistance` | `ast` TP / 105 | `ast` FP / 184 | Precision₁ (`ast`) | Brier (`ast`) | ECE₅ (`ast`) | Cặp hành vi | Đạt `WIN*` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Đối chứng cũ:** `R1` (TF–IDF bigram + LR) | 0,350 | 0,7290 | 0,7290 | 0,7200 | 78 | 51 | 60,5% | 0,1572 | 0,0638 | 3/10 | — |
| **Đối chứng cũ:** `R2` (MiniLM đoạn + LR) | 0,350 | 0,7485 | 0,7413 | 0,8078 | 82 | 29 | 73,9% | 0,1334 | 0,0590 | 1/10 | — |
| **Đối chứng thắng trước:** `mean_lr` (50/50 R1+R2) | 0,350 | 0,7548 | 0,7323 | 0,7873 | 86 | 40 | 68,3% | 0,1332 | 0,0384 | 2/10 | Mốc so sánh |
| **Track 1 (Thuần cổ điển):** `C3_rich_lexical_lr` | 0,286 (`t_A_cov`) | 0,6867 | 0,6951 | 0,7359 | **88** | 58 | 60,3% | 0,1502 | 0,0503 | 0/10 | Vượt R1 ở `ast` |
| **Track 2 (Cùng MiniLM):** `M4_gbdt_dense` | **0,350** | **0,7595** | **0,7385** | **0,8092** | **84** | **31** | 73,0% | **0,1255** | **0,0295** | 2/10 | **`WIN*`** |
| **Track 2 (Cùng MiniLM):** `M7_minilm_recall_blend` | 0,343 (`t_A_cov`) | **0,7594** | **0,7562** | **0,8059** | **84** | **32** | 72,4% | 0,1279 | 0,0547 | 2/10 | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E4_bge_goemo_fusion_lr` | **0,350** | **0,8048** | **0,8107** | **0,8272** | **86** | **28** | 75,4% | 0,1102 | 0,0306 | **9/10** | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E5_bge_goemo_svm` | **0,350** | **0,8108** | **0,8192** | **0,8395** | **84** | **22** | 79,2% | **0,1092** | 0,0363 | 8/10 | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E6_bge_goemo_gbdt` | 0,301 (`t_A_cov`) | **0,8009** | **0,8038** | **0,8205** | **86** | **30** | 74,1% | 0,1142 | **0,0265** | **9/10** | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E8_lexgoemo_bge_mean` | **0,350** | **0,7932** | **0,7964** | **0,8414** | **87** | **25** | 77,7% | 0,1164 | 0,0475 | 8/10 | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E9_tri_view_mean` | 0,374 (`t_A_cov`) | **0,8097** | **0,8012** | **0,8516** | **87** | **22** | **79,8%** | 0,1135 | 0,0569 | 8/10 | **`WIN*`** |
| **Track 3 (BGE+GoEmo):** `E10_tri_view_logit` | **0,350** | **0,8063** | **0,7982** | **0,8448** | **87** | **24** | 78,4% | 0,1121 | 0,0470 | 8/10 | **`WIN*`** |

*Lưu ý về ngưỡng `t_A_cov`:* ngưỡng được tính **hoàn toàn lồng trong A** (ở mỗi fold ngoài chỉ dùng phần fit của A; với B và 10 cặp hành vi chỉ dùng 2.042 điểm OOF của A) để đạt đúng tỷ lệ bao phủ `971/1.050` (92,48%) giống `mean_lr` trên A, tuyệt đối không nhìn B hoặc thông tin subreddit khi chọn ngưỡng. Toàn bộ các ứng viên `E4`, `E5`, `E8`, `E9`, `E10` đều đạt `WIN*` tại **cả** ngưỡng cố định `0,350` lẫn ngưỡng `t_A_cov`.

---

## 2. Kết quả chi tiết từng nhánh thí nghiệm

### 2.1 Nhánh 1 — ML truyền thống thuần túy (0 DL, chỉ văn bản thưa & đặc trưng ngữ đoạn)

Mục tiêu: kiểm định các kỹ thuật tốt nhất trong tài liệu cổ điển không dùng mạng nơ-ron (`LogCountRatioNorm`, `BiNormalSeparation`, `char_wb`, `16 đặc trưng diễn ngôn/tâm lý ngôn ngữ tự tính`, `Random Subspace`, `ComplementNB` và blending).

| Mô hình (tại `t = 0,350`) | Macro-F1 A | Macro-F1 `anxiety` | Macro-F1 `assistance` | `ast` TP / FP | ROC-AUC A | ROC-AUC `ast` | Brier `ast` | ECE₅ `ast` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1` · TF–IDF bigram + LR (đối chứng) | 0,7290 | 0,7290 | 0,7200 | 78 / 51 | 0,8349 | 0,8364 | 0,1572 | 0,0638 |
| `C1_nblr_norm` (NB-LCR chuẩn hóa L2) | 0,7088 | 0,7165 | 0,6943 | 78 / 59 | 0,8335 | 0,8193 | 0,1633 | 0,0554 |
| `C2_bns_lr` (Bi-Normal Separation 6k) | 0,6914 | 0,6537 | 0,6623 | 78 / 69 | 0,8329 | 0,7826 | 0,1765 | 0,0457 |
| `C3_rich_lexical_lr` (Word+Char+Discourse) | 0,7181 | 0,7251 | **0,7318** | **81 / 51** | 0,8416 | **0,8511** | **0,1502** | 0,0503 |
| `C4_subspace_nblr` (25× Bagging L2-NBLR) | 0,7035 | 0,7129 | 0,7039 | 78 / 56 | 0,8313 | 0,8204 | 0,1626 | 0,0578 |
| `C5_cnb_cal` (ComplementNB + sigmoid) | **0,7253** | **0,7298** | 0,7248 | 76 / 47 | **0,8480** | 0,8271 | 0,1601 | 0,0624 |
| `C6_classical_blend` (trung bình xác suất) | 0,7131 | 0,7095 | 0,7200 | 78 / 51 | 0,8476 | 0,8349 | 0,1555 | **0,0372** |
| `C6_classical_logit_blend` (trung bình logit) | 0,7139 | 0,7110 | 0,7264 | 78 / 49 | 0,8477 | 0,8356 | 0,1554 | 0,0407 |

**Phát hiện khoa học cốt lõi của Nhánh 1:**
- **Vì sao trọng số từ có giám sát (`C1_nblr_norm`, `C2_bns_lr`) lại tụt điểm ở cộng đồng mới?** Trong khi `NB-SVM` và `BNS` hoạt động rất tốt khi dữ liệu huấn luyện và đánh giá cùng phân phối chủ đề (như IMDb hoặc 20 Newsgroups), tại Dreaddit 8 cộng đồng A (`ptsd`, `domesticviolence`, `relationships`…) có nhiều từ khóa đặc thù gắn mạnh với nhãn 1 trong A. Trọng số có giám sát khuếch đại chính những từ chủ đề đó và giảm trọng số các từ phổ quát, làm `AUC_ast` của `C2_bns_lr` rơi xuống `0,7826` và `C1_nblr_norm` xuống `0,8193` (cùng cơ chế với kết quả `Delta TF-IDF` trước đây).
- **Những gì thực sự hiệu quả trong ML thuần cổ điển:** Kết hợp **Word TF–IDF + `char_wb` (3–5) + 16 đặc trưng diễn ngôn/ngôi kể/thời điểm/phủ định không rò rỉ** (`C3_rich_lexical_lr`) đẩy `ROC-AUC` trên `assistance` từ `0,8364` lên **`0,8511`** và hạ Brier từ `0,1572` xuống **`0,1502`**; tại ngưỡng thuần A `t_A_cov = 0,286`, `C3` trở thành mô hình thuần cổ điển duy nhất đạt `quality_pass = True` trên cả 3 miền (`88/105` TP tại `assistance`, Macro-F1 `0,7359`, dù `A` và `anxiety` giảm xuống `0,6867`/`0,6951` do ngưỡng thấp). Trong khi đó, **`C5_cnb_cal`** đạt **`AUC_A = 0,8480`** cao nhất nhánh cổ điển.
- **Trần giới hạn của túi từ thuần:** Không có mô hình thuần cổ điển nào chạm được `mean_lr` ở cả 3 miền hay đạt `>= 84/105` ở ngưỡng `0,350`, khẳng định sự cần thiết của biểu diễn ngữ cảnh khi chuyển sang cộng đồng mới (`assistance`).

---

### 2.2 Nhánh 2 — Giữ nguyên MiniLM đóng băng (`1110a243`) + Nâng cấp biểu diễn câu & họ mô hình

Mục tiêu: kiểm tra xem **không cần đổi encoder**, chỉ bằng cách loại bỏ giới hạn 256 token (pooling trung bình/max/câu cuối theo từng câu), loại thành phần chung (`CommonComponentRemover`, Arora et al. 2017), tạo đặc trưng Multiple-Instance câu (`SentenceMILFeaturizer`), thử nghiệm `RBF-SVM`, `WideMLP`, `HistGradientBoosting` (`GBDT`) và tổ hợp đa dạng họ mô hình thì có vượt `mean_lr` hay không.

| Mô hình (tại `t = 0,350` nếu không ghi khác) | `t_B` | Macro-F1 A | Macro-F1 `anx` | Macro-F1 `ast` | `ast` TP / FP | ROC-AUC (A / `anx` / `ast`) | Brier `ast` | ECE₅ `ast` |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `M1_swem_fusion_lr` (`ensemble=True`) | 0,350 | 0,7724 | 0,7772 | 0,7914 | 78 / 29 | 0,8770 / 0,8737 / 0,8972 | 0,1287 | 0,0551 |
| `M1_cal_ablation_ensFalse` (`ensemble=False`) | 0,350 | **0,7755** | **0,7846** | 0,7981 | 78 / 27 | 0,8769 / 0,8750 / **0,8981** | 0,1278 | 0,0571 |
| `M2_mil_dense_svm` (RBF SVM + MIL + Discourse) | 0,350 | 0,7619 | 0,7741 | **0,8097** | 80 / **26** | 0,8674 / 0,8685 / 0,8860 | 0,1289 | 0,0507 |
| `M3_widemlp_hybrid` (150-SVD + SWEM + MLP 256) | 0,350 | 0,7729 | 0,7519 | 0,8022 | 79 / 27 | 0,8711 / 0,8689 / 0,8969 | 0,1283 | 0,0482 |
| **`M4_gbdt_dense`** (64-SVD + PCA + MIL + GBDT) | **0,350** | **0,7595** | **0,7385** | **0,8092** | **84 / 31** | 0,8680 / 0,8530 / 0,8936 | **0,1255** | **0,0295** |
| `M5_minilm_diverse_mean` (5 họ mô hình) | 0,350 | 0,7623 | 0,7361 | 0,8011 | 82 / 31 | **0,8782** / 0,8714 / 0,8947 | 0,1282 | 0,0513 |
| `M6_minilm_diverse_logit` (5 họ mô hình, logit) | 0,350 | 0,7656 | 0,7515 | 0,8071 | 81 / 28 | **0,8782** / 0,8711 / 0,8950 | 0,1276 | 0,0398 |
| **`M7_minilm_recall_blend`** (`R1+R2+M1+M2`) @ `t_A_cov` | **0,343** | **0,7594** | **0,7562** | **0,8059** | **84 / 32** | 0,8778 / **0,8751** / 0,8958 | 0,1279 | 0,0547 |

**Phát hiện khoa học cốt lõi của Nhánh 2:**
- **Thành công trên đúng MiniLM cũ:** `M4_gbdt_dense` đạt `WIN*` ngay tại `t = 0,350` (`+0,0219` Macro-F1 ở `assistance`, giảm FP từ `40 → 31` mà vẫn giữ `84/105` TP, ECE₅ `0,0295`), còn `M7_minilm_recall_blend` đạt `WIN*` tại ngưỡng thuần A `t_A_cov = 0,343` (`+0,0239` trên `anxiety`, `+0,0186` trên `assistance`, giảm FP từ `40 → 32`).
- **Tách riêng hiệu ứng `CalibratedClassifierCV(ensemble=True)` vs `ensemble=False`:** Trên `M1`, `ensemble=False` (`0,7755 / 0,7846 / 0,7981`, ECE₅ A = `0,0125`) nhỉnh hơn nhẹ `ensemble=True` (`0,7724 / 0,7772 / 0,7914`, ECE₅ A = `0,0188`), cho thấy trên bộ đặc trưng tuyến tính 2.042 mẫu, refit toàn phần kết hợp một sigmoid tổng thể vẫn rất hiệu quả.
- **Lớp câu và GBDT trên biểu diễn nén:** Việc chuyển từ 15.000 chiều TF–IDF thưa sang biểu diễn nén kết hợp `TruncatedSVD(64) + PCA(64) + PCA(32) + 6 đặc trưng MIL + 16 đặc trưng diễn ngôn` giúp `HistGradientBoostingClassifier` học được tương tác phi tuyến mượt mà, khắc phục nhược điểm chia trục của cây trên ma trận thưa. Tuy vậy, do MiniLM vốn được tiền huấn luyện cho độ tương đồng câu nói chung (chứ không chuyên biệt cảm xúc hay thời điểm/phủ định), toàn bộ các biến thể MiniLM đều chỉ qua `1/10–2/10` cặp hành vi `challenge_pairs.json`.

---

### 2.3 Nhánh 3 — Nâng cấp Encoder đóng băng: `BGE-small-en-v1.5` + `RoBERTa-GoEmotions` + ML truyền thống

Mục tiêu: thay bộ mã hóa MiniLM (tối đa 256 token) bằng bộ mã hóa hiện đại **512 token** (`BAAI/bge-small-en-v1.5`, 384 chiều CLS) kết hợp bộ trích xuất **28 xác suất/logit cảm xúc mịn** (`SamLowe/roberta-base-go_emotions-onnx`, lượng tử hóa ONNX 128 MB) đưa qua **các bộ phân loại ML truyền thống** (Logistic Regression, RBF-SVM, HistGradientBoosting) và tổ hợp đa góc nhìn.

**Kiểm tra hợp lệ GoEmotions (Sanity Check trước thí nghiệm):**
- Đoạn sắp đến hạn tiền thuê nhà (`time-1` vế Stress): Top-5 xác suất của `roberta-base-go_emotions-onnx` là `neutral (0,8423)`, `realization (0,0502)`, `disappointment (0,0367)`, `annoyance (0,0168)`, `approval (0,0135)`.
- Đoạn đã trả tiền và nhẹ nhõm (`time-1` vế Non-stress): Top-5 là `joy (0,1943)`, `approval (0,1450)`, `relief (0,1425)`, `caring (0,1347)`, `nervousness (0,1313)`.
- Cả hai encoder BGE-small và GoEmotions với `max_length=512` đạt **0 đoạn bị cắt cụt** (`0 / 2.834` và `0 / 20` cặp hành vi), so với 17 đoạn bị cắt ở MiniLM 256 token.

| Mô hình (`t = 0,350`, trừ mục ghi `t_A_cov`) | `t_B` | Macro-F1 A | Macro-F1 `anx` | Macro-F1 `ast` | `ast` TP / FP | ROC-AUC (A / `anx` / `ast`) | Brier `ast` | ECE₅ `ast` | Cặp hành vi | Đạt `WIN*` |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| `E1_bge_lr` (chỉ BGE đoạn + LR) | 0,350 | 0,7859 | 0,7761 | 0,8216 | 78 / **20** | 0,8871 / 0,8960 / 0,9042 | 0,1259 | 0,0640 | 7/10 | — |
| `E2_goemo_lr` (chỉ 28 cảm xúc GoEmo + LR) | 0,350 | 0,7459 | 0,7418 | 0,7885 | **88** / 42 | 0,8619 / 0,8771 / 0,8822 | 0,1312 | 0,0345 | 5/10 | — |
| `E3_lexical_goemo_lr` (TF-IDF+NBLR+GoEmo) | 0,350 | 0,7770 | 0,7592 | 0,7617 | 82 / 43 | 0,8857 / 0,8873 / 0,8850 | 0,1320 | **0,0180** | 6/10 | — |
| **`E4_bge_goemo_fusion_lr`** (Hợp nhất + LR) | **0,350** | **0,8048** | **0,8107** | **0,8272** | **86 / 28** | 0,9090 / 0,9124 / 0,9160 | 0,1102 | 0,0306 | **9/10** | **`WIN*`** |
| **`E5_bge_goemo_svm`** (BGE+GoEmo+MIL+Discourse + RBF SVM) | **0,350** | **0,8108** | **0,8192** | **0,8395** | **84 / 22** | 0,9079 / 0,9126 / 0,9078 | **0,1092** | 0,0363 | 8/10 | **`WIN*`** |
| `E6_bge_goemo_gbdt` (64-SVD + PCA + GoEmo + GBDT) | 0,350 | **0,8160** | 0,8146 | 0,8205 | 81 / 24 | 0,9086 / 0,9047 / 0,9092 | 0,1142 | 0,0265 | **9/10** | — (`astTP=81`) |
| `E6_bge_goemo_gbdt` @ `t_A_cov` | **0,301** | **0,8009** | **0,8038** | **0,8205** | **86 / 30** | 0,9086 / 0,9047 / 0,9092 | 0,1142 | 0,0265 | **9/10** | **`WIN*`** |
| `E7_bge_r1_mean` (50/50 R1 + E1_bge) | 0,350 | 0,7668 | 0,7713 | 0,7952 | 83 / 34 | 0,8890 / 0,8871 / 0,8949 | 0,1279 | 0,0336 | 6/10 | — |
| **`E8_lexgoemo_bge_mean`** (50/50 E3 + E1) | **0,350** | **0,7932** | **0,7964** | **0,8414** | **87 / 25** | 0,9052 / 0,9136 / 0,9156 | 0,1164 | 0,0475 | 8/10 | **`WIN*`** |
| **`E9_tri_view_mean`** (6 mô hình, prob mean) | **0,350** | **0,8028** | **0,7893** | **0,8380** | **87 / 26** | 0,9113 / **0,9155** / 0,9157 | 0,1135 | 0,0569 | 8/10 | **`WIN*`** |
| **`E9_tri_view_mean`** @ `t_A_cov` | **0,374** | **0,8097** | **0,8012** | **0,8516** | **87 / 22** | 0,9113 / **0,9155** / 0,9157 | 0,1135 | 0,0569 | 8/10 | **`WIN*`** |
| **`E10_tri_view_logit`** (6 mô hình, logit mean) | **0,350** | **0,8063** | **0,7982** | **0,8448** | **87 / 24** | **0,9118** / 0,9151 / 0,9167 | 0,1121 | 0,0470 | 8/10 | **`WIN*`** |
| `E11_all_encoders_blend` (MiniLM+BGE+GoEmo) | 0,350 | 0,8029 | 0,7944 | 0,8266 | 85 / 27 | 0,9098 / 0,9140 / **0,9179** | 0,1131 | 0,0578 | 6/10 | **`WIN*`** |

*Mức tham chiếu tại ngưỡng chuẩn `t = 0,500` (không tối ưu recall 80% nhưng phản ánh ranh giới tự nhiên sau hiệu chỉnh):* `E4_bge_goemo_fusion_lr` đạt Macro-F1 **`0,8324 / 0,8381 / 0,8421`** (`78/105` TP, `14` FP, `9/10` cặp hành vi), còn `E9_tri_view_mean` đạt **`0,8308 / 0,8483 / 0,8211`** — cao hơn đáng kể mốc tham chiếu BERT-base trong bài báo gốc Dreaddit (~0,798–0,807 F1, tuy khác split 715 test vs A/B).

---

## 3. Khoảng tin cậy Bootstrap 95%, Phân tích đảo lỗi & Kiểm tra hành vi

### 3.1 Khoảng tin cậy ghép cặp theo nhóm bài (1.000 lượt bootstrap) so với `mean_lr`

| Ứng viên (tại `t = 0,350`, riêng M7/E9 thêm `t_A_cov`) | Δ Macro-F1 A `[95% CI]` | Δ Macro-F1 `anxiety` `[95% CI]` | Δ Macro-F1 `assistance` `[95% CI]` | Đổi lỗi `ast` vs `mean_lr` (FN / FP) |
| --- | :---: | :---: | :---: | --- |
| `M4_gbdt_dense` (`t=0,350`) | +0,0047 `[-0,0101, +0,0190]` | +0,0061 `[-0,0267, +0,0385]` | +0,0219 `[-0,0200, +0,0615]` | `+7/−9` FN, **`+14/−5` FP** |
| `M7_minilm_recall_blend` (`t_A_cov=0,343`) | +0,0046 `[-0,0057, +0,0142]` | +0,0238 `[-0,0013, +0,0495]` | +0,0186 `[-0,0153, +0,0484]` | `+3/−5` FN, `+9/−1` FP |
| `E4_bge_goemo_fusion_lr` (`t=0,350`) | **+0,0500** `[+0,0324, +0,0669]` | **+0,0784** `[+0,0427, +0,1164]` | +0,0400 `[-0,0070, +0,0869]` | `+9/−9` FN, **`+21/−9` FP** |
| `E5_bge_goemo_svm` (`t=0,350`) | **+0,0560** `[+0,0375, +0,0728]` | **+0,0869** `[+0,0447, +0,1297]` | **+0,0522** `[+0,0065, +0,0990]` | `+7/−9` FN, **`+23/−5` FP** |
| `E8_lexgoemo_bge_mean` (`t=0,350`) | **+0,0383** `[+0,0221, +0,0545]` | **+0,0641** `[+0,0310, +0,0984]` | **+0,0541** `[+0,0105, +0,0959]` | `+8/−7` FN, **`+21/−6` FP** |
| `E10_tri_view_logit` (`t=0,350`) | **+0,0514** `[+0,0344, +0,0667]` | **+0,0659** `[+0,0299, +0,1060]` | **+0,0575** `[+0,0144, +0,1051]` | **`+10/−9` FN, `+19/−3` FP** |
| `E9_tri_view_mean` (`t_A_cov=0,374`) | **+0,0548** `[+0,0372, +0,0702]` | **+0,0688** `[+0,0337, +0,1092]` | **+0,0643** `[+0,0207, +0,1116]` | **`+10/−9` FN, `+21/−3` FP** |

Bốn cấu hình `E5_bge_goemo_svm`, `E8_lexgoemo_bge_mean`, `E9_tri_view_mean` (`t_A_cov`) và `E10_tri_view_logit` có **khoảng tin cậy 95% nằm hoàn toàn phía trên 0 trên cả 3 miền cùng lúc**. So với baseline từ vựng `R1`, `E10_tri_view_logit` sửa được **15 ca bỏ sót** (chỉ thêm 6 ca mới, tăng ròng +9 TP: `78 → 87`) và xóa bỏ **29 ca báo nhầm** (chỉ thêm 2 ca mới, giảm ròng −27 FP: `51 → 24`).

### 3.2 Phân tích theo mức đồng thuận của người gán nhãn tại `assistance` (`t = 0,350`)

Tách riêng 289 đoạn ở `assistance` thành nhóm đồng thuận thấp (`confidence <= 0,6`: 80 đoạn, 33 Stress) và nhóm đồng thuận cao (`confidence > 0,6`: 209 đoạn, 72 Stress):

- **Nhóm đồng thuận cao (`confidence > 0,6`, `n=209`, `pos=72`):**
  - `R1`: Macro-F1 `0,7680` · Recall `54/72 (75,0%)` · FP `27`
  - `mean_lr`: Macro-F1 `0,8384` · Recall `59/72 (81,9%)` · FP `18`
  - `M4_gbdt_dense`: Macro-F1 `0,8947` · Recall `63/72 (87,5%)` · FP `11`
  - `E4_bge_goemo_fusion_lr`: Macro-F1 `0,8954` · Recall `64/72 (88,9%)` · FP `12`
  - **`E10_tri_view_logit`**: Macro-F1 **`0,9108`** · Recall **`65/72 (90,3%)`** · FP **`10`**
- **Nhóm đồng thuận thấp (`confidence <= 0,6`, `n=80`, `pos=33`):** `E10_tri_view_logit` nâng Macro-F1 từ `0,5874` (`R1`) / `0,6498` (`mean_lr`) lên **`0,6815`** (giảm FP từ `24`/`22` xuống `14`, đạt `22/33` TP so với `27/33` của `mean_lr`).

Điều này chứng tỏ phần lớn sai số còn sót lại nằm ở nhóm văn bản mà chính các người gán nhãn Reddit ban đầu cũng bất đồng, trong khi ở các đoạn Stress rõ ràng (`conf > 0,6`), mô hình cải tiến đạt recall **90,3%** và cắt gần một nửa số báo nhầm (`18 → 10`).

### 3.3 Kiểm tra hành vi trên 10 cặp tương phản / bất biến (`challenge_pairs.json`, `t = 0,350`)

| Mô hình | `neg-1` | `neg-2` | `time-1` (tiền thuê) | `time-2` | `spk-1` | `spk-2` | `imp-1` | `imp-2` | `typo-1` | `typo-2` | Tổng qua |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R1` (TF-IDF bigram) | ✗ | ✗ | ✗ `(0,614→0,854)` | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | **3/10** |
| `mean_lr` (R1+MiniLM) | ✗ | ✗ | ✗ `(0,536→0,824)` | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | **2/10** |
| `M4_gbdt_dense` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | **2/10** |
| `E1_bge_lr` | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | **7/10** |
| **`E4_bge_goemo_fusion_lr`** | **✓** | **✓** | **✓ `(0,789→0,252)`** | ✗ | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **9/10** |
| `E6_bge_goemo_gbdt` | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **9/10** |
| `E10_tri_view_logit` | ✓ | ✓ | ✓ `(0,703→0,307)` | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | **8/10** |

Trên cặp kinh điển **`time-1`** (vốn đánh lừa cả `R1`, `R2`, `mean_lr`, `stacking_lr` và toàn bộ các biến thể MiniLM vì cả hai vế đều chứa từ *"worried"* và *"due"*), `E4_bge_goemo_fusion_lr` chấm vế đang lo tiền thuê **`0,7889`** (Stress) và vế đã trả xong nhẹ nhõm **`0,2518`** (Non-stress) — phân tách đúng với biên độ lên tới `0,537`. Cặp duy nhất `E4` chưa vượt ngưỡng `0,35` là `time-2` (`0,6431` ở vế kể lại tháng trước từng lo lắng vs `0,9730` ở vế đang lo — đúng thứ tự xếp hạng nhưng vế quá khứ vẫn cao hơn `0,35`).

---

## 4. Đánh đổi tài nguyên, tốc độ CPU & khả năng triển khai

| Thành phần / Đường ống | Dung lượng ONNX trên đĩa | Thời gian trích xuất 16.092 đoạn/câu (CPU) | Thời gian fit + CV 5×3 fold | Ghi chú triển khai |
| --- | ---: | ---: | ---: | --- |
| `R1` / `C3_rich_lexical_lr` (thuần cổ điển) | 0 MB | 0 giây | 6–30 giây | Nhẹ nhất, giải thích trực tiếp từng từ; nhưng không đạt sàn 84/105 ở ngưỡng `0,35`. |
| `all-MiniLM-L6-v2` (`1110a243`, 256 tok) + `M4_gbdt_dense` | 90,87 MB | 56,29 giây | 34,13 giây | Dùng đúng encoder sẵn có; đạt `WIN*` tại `0,350`, nhưng hạn chế về cặp phủ định/thời điểm (2/10). |
| `BAAI/bge-small-en-v1.5` (512 tok) + `E1_bge_lr` | 133,81 MB | 158,83 giây | 1,05 giây | 0 đoạn bị cắt cụt; đạt 7/10 cặp hành vi nhưng recall `assistance` là `78/105`. |
| `roberta-base-go_emotions-onnx` (quantized, 512 tok) | 127,51 MB | 362,66 giây | — | Cung cấp 28 xác suất/logit cảm xúc mịn hoàn toàn suy luận từ văn bản thô. |
| **`E4_bge_goemo_fusion_lr`** (BGE + GoEmo + Lexical + LR) | 261,32 MB | ~521 giây (cả 2 encoder) | 27,75 giây | Điểm cân bằng tốt nhất cho **1 mô hình đơn**: `86/105` TP, `28` FP, **`9/10` cặp hành vi**, độ trễ dự đoán tuyến tính gần như tức thời sau khi mã hóa. |
| **`E10_tri_view_logit`** (6 mô hình đa họ) | 261,32 MB | ~521 giây (dùng chung cache) | 129,94 giây tổng (`C1+E1+E2+E4+E5+E6`) | Tốt nhất về AUC (`0,9118`/`0,9167`) và giảm FP (`24`), `87/105` TP, CI 95% dương trên cả 3 miền. |

*(Lưu ý khi triển khai thực tế: ở suy luận đơn lẻ trên Flask, chi phí mã hóa 1–5 câu chỉ tốn vài chục mili-giây trên CPU, khác với con số 521 giây dùng để mã hóa hàng loạt 16.092 đoạn/câu duy nhất trong thí nghiệm offline.)*

---

## 5. Giới hạn phương pháp luận & Lưu ý trung thực

1. **Tái sử dụng tập phát triển B:** `anxiety` và `assistance` đã được tham chiếu qua nhiều vòng thử nghiệm trước đây (pilot, R2, stacking, LIWC). Mặc dù mọi mô hình và ngưỡng `t_A_cov` trong chiến dịch này đều chỉ học trên `A`, kết quả trên B vẫn mang tính **phát triển (development benchmark)**, không thay thế được đánh giá ngoài nền tảng một lần trên **Tập C độc lập** (`0` lần chấm).
2. **Dịch chuyển miền giữa GoEmotions và Dreaddit:** `roberta-base-go_emotions-onnx` được huấn luyện trên bình luận Reddit ngắn theo nhãn cảm xúc, nên đôi khi gán xác suất `neutral` cao cho các đoạn kể chuyện tài chính trầm lắng — đó là lý do `E2_goemo_lr` đơn lẻ đạt `0,7459 / 0,7418 / 0,7885`, nhưng khi kết hợp với từ vựng TF–IDF và ngữ nghĩa `BGE-small` (`E4`, `E5`, `E8`, `E10`) thì bổ trợ rất mạnh.
3. **Mô hình demo Flask hiện tại chưa thay đổi:** `model/stress_model.joblib` (TF–IDF unigram + LR) được giữ nguyên theo khóa T08 để bảo toàn cơ chế giải thích từ `wⱼxⱼ` trên giao diện web; mọi nâng cấp lên `M4` hoặc `E4`/`E10` cần quyết định riêng nếu muốn thay thế mô hình triển khai.

---

## 6. Lệnh tái lập & Mã băm kiểm chứng

```bash
# 1. Chạy unit test kiểm tra các transformer & hàng rào bảo vệ (không chạm dreaddit-test.csv)
.venv/bin/python -m unittest -v docs/experiments/test_improvements.py

# 2. Chạy từng nhánh (hoặc --track all; dùng --offline sau lần tải đầu tiên)
.venv/bin/python -m docs.experiments.run_improvements --track classical --offline
.venv/bin/python -m docs.experiments.run_improvements --track minilm --offline
.venv/bin/python -m docs.experiments.run_improvements --track encoders
```

- **Tệp thực thi & kiểm thử:** [run_improvements.py](experiments/run_improvements.py) · [test_improvements.py](experiments/test_improvements.py)
- **Kết quả chi tiết JSON:** `data/runs/improvements_classical.json`, `data/runs/improvements_minilm.json`, `data/runs/improvements_encoders.json`, `data/runs/improvements_summary.json`
- **Kiểm chứng tính tất định (`--track classical --offline`):** Khớp tuyệt đối `atol = 1e-12` qua toàn bộ 7 mô hình và đối chứng `R1`, `R2` khớp `data/runs/embedding.json` đến `1e-12`.
- **SHA-256 tài nguyên đã ghim:**
  - `dreaddit.zip`: `6c7d8859764231cca47410d6995d8941ac45b08a446a561923fd73b34f3f61cb`
  - `BAAI/bge-small-en-v1.5` (`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `onnx/model.onnx`): `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35`
  - `SamLowe/roberta-base-go_emotions-onnx` (`90ee0c1c4796d370e68968687b8ba51fc11224f4`, `onnx/model_quantized.onnx`): `0c1981c5b479674747911c8e2228f0c4ec90bf47bf66e830f7d4fc62be082958`
  - `model/stress_model.joblib` (giữ nguyên không đổi): `222e0a0a620c9d773afad1179dfb99e198838a99810951543f3a7eadeb5b87ed`
