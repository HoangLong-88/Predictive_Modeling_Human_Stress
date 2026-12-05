# Dùng MiniLM có giúp mô hình tìm được nhiều đoạn Stress hơn?

Trong cộng đồng Reddit `assistance`, người đọc đã gán nhãn **Stress cho 105 đoạn** và **Non-stress cho 184 đoạn**. Nhóm muốn tìm được ít nhất **84 trong 105 đoạn Stress** (80%), đồng thời hạn chế số đoạn Non-stress bị báo nhầm. Hai cách kết hợp mô hình cho hai kết quả khác nhau.

- **Lấy trung bình hai điểm** tìm được **86/105** đoạn Stress và báo nhầm **40** đoạn Non-stress.
- **Học cách kết hợp hai điểm (stacking)** tìm được **75/105** đoạn Stress và báo nhầm **23** đoạn Non-stress.

Như vậy, nếu người dùng cần đọc được nhiều đoạn có biểu hiện stress, cách lấy trung bình tìm thêm 11 đoạn trong tập này. Đổi lại, người dùng phải đọc thêm 17 đoạn bị báo nhầm. Các số liệu dưới đây là kết quả thí nghiệm ngày 30/11/2026. Demo Flask dùng mô hình gốc xét từng từ.

## Stacking LR so với pipeline unigram gốc

Mô hình gốc xét từng từ trong đoạn rồi dùng hồi quy logistic (LR) để dự đoán nhãn. Stacking cũng dùng LR, nhưng mô hình cuối nhận **hai điểm dự đoán cho cùng một đoạn**. Nhóm huấn luyện lại mô hình gốc và dùng cùng ngưỡng 0,35 cho cả hai.

**Câu hỏi 1. Mô hình nào phân biệt hai nhãn tốt hơn?** Nhóm dùng *macro-F1*. Với mỗi nhãn, điểm F1 tính đến cả việc bỏ sót đoạn thuộc nhãn đó lẫn việc gán nhầm nhãn đó cho đoạn khác. Macro-F1 lấy trung bình hai điểm F1, nên hai nhãn có trọng lượng bằng nhau. Điểm chạy từ 0 đến 1, càng cao càng tốt. A gồm tám cộng đồng dùng để huấn luyện. Hai cộng đồng `anxiety` và `assistance` được giữ riêng để xem mô hình xử lý cách viết ở cộng đồng khác ra sao.

| Tập được chấm | Macro-F1 gốc | Macro-F1 stacking | Bỏ sót Stress, gốc → stacking | Báo nhầm Non-stress, gốc → stacking |
|---|---:|---:|---:|---:|
| A · 2.042 đoạn | 0,7244 | 0,7715 | 144 → 119 | 405 → 339 |
| anxiety · 503 đoạn | 0,7515 | 0,7882 | 17 → 22 | 83 → 67 |
| assistance · 289 đoạn | 0,7007 | 0,7988 | 31 → 30 | 52 → 23 |

Stacking có điểm cao hơn trên **cả ba tập**. Ở `assistance`, số báo nhầm giảm **29 đoạn**, còn số đoạn Stress bị bỏ sót chỉ giảm **1**. Ở `anxiety`, số bỏ sót thậm chí còn tăng từ 17 lên 22 dù điểm chung cao hơn.

**Câu hỏi 2. Có tìm được 80% số đoạn Stress ở `assistance` không?** Có thể nhìn cùng kết quả theo hai cách, tùy câu hỏi của người dùng.

| Người dùng muốn biết gì? | Cách tính cho stacking | Kết quả |
|---|---|---:|
| Trong 105 đoạn được người đọc gán nhãn Stress, mô hình tìm được bao nhiêu? (*recall*) | 75 tìm được / 105 đoạn Stress | **71,4%** |
| Khi mô hình báo Stress, bao nhiêu lần nó báo đúng? (*precision*) | 75 báo đúng / (75 báo đúng + 23 báo nhầm) | **76,5%** |

Để đạt 80% recall, stacking cần tìm được 84 đoạn. Kết quả 75 đoạn còn **thiếu 9**. So với mô hình gốc, stacking tăng precision từ 58,7% lên 76,5% nhưng chỉ tìm thêm một đoạn Stress (74 lên 75).

### Tầng cuối đã học gì?

Hai điểm đầu vào đến từ hai cách đọc văn bản. Cách thứ nhất xét cả từ, từng câu và toàn đoạn. Cách thứ hai lấy trung bình điểm của một mô hình xét từ và một mô hình xét ngữ cảnh toàn đoạn. LR cuối học từ những ví dụ có nhãn để kết hợp hai điểm này.

Nhóm xem riêng **27 đoạn** mà cách thứ hai báo Stress còn cách thứ nhất báo Non-stress. Trong đó có **10 đoạn Stress** theo nhãn của người đọc. Stacking chỉ nhận ra **2 trong 10**, bỏ sót 8. Với **17 đoạn Non-stress** còn lại, stacking tránh được 15 báo nhầm. Ví dụ này cho thấy vì sao số báo nhầm giảm nhiều trong khi số đoạn Stress tìm được tăng ít.

Trên 10 cặp câu tự viết để thử những thay đổi nhỏ về ý nghĩa, stacking và mô hình gốc cùng xử lý đúng 2 cặp. Hai cộng đồng đánh giá đã được xem trong các vòng trước và gợi ý cách làm stacking. Nhóm vẫn cần dữ liệu mới để biết kết quả có lặp lại ở nơi khác hay không.

### Cách tái lập

Từ thư mục dự án, chạy `python experiment.py --stacking` hoặc phần 16 trong notebook. Kết quả theo từng đoạn nằm ở `data/runs/stacking.json`. [Notebook thực nghiệm](../notebooks/thuc_nghiem_dreaddit.ipynb)

<details>
<summary>Chi tiết huấn luyện và khoảng ước lượng cho người muốn kiểm tra lại</summary>

Nhóm chia A thành 5 phần theo bài viết. Mỗi lượt giữ một phần để chấm. Trong bốn phần dùng để học, nhóm lại chia thành 5 phần để tạo điểm đầu vào cho LR cuối. Mỗi điểm này đến từ mô hình chưa học bài viết tương ứng. Trong mỗi lần học, các mô hình đầu xây lại từ vựng và hiệu chỉnh xác suất bằng sigmoid trên 3 phần theo nhóm. Đến lượt chấm các cộng đồng B, LR cuối học từ điểm dự đoán ngoài mẫu của toàn A, còn các mô hình đầu học lại trên toàn A.

LR cuối có hệ số chặn, dùng L2 và C=1. Khi học trên toàn A, log-odds bằng `−2,917 + 2,887 × p_câu + 2,930 × p_trung_bình`. Nếu hai điểm đầu vào bằng nhau, chúng phải đạt khoảng 0,395 để điểm cuối đạt ngưỡng 0,35.

Để xem mức tăng macro-F1 dao động bao nhiêu khi đổi mẫu bài viết, nhóm lấy mẫu lại 1.000 lần, mỗi lần dùng cùng các bài cho hai mô hình (bootstrap ghép cặp, seed 42). Trên A, mức tăng là 4,71 điểm phần trăm (khoảng 95% từ 2,84 đến 6,38). Ở `anxiety`, mức tăng là 3,68 (0,10 đến 7,46). Ở `assistance`, mức tăng là 9,80 (4,72 đến 15,13). Các khoảng này chưa điều chỉnh cho việc so sánh nhiều cấu hình.

</details>

## Hai LR bổ trợ nhau như thế nào?

Trong thí nghiệm trước stacking, nhóm so với **R1**. R1 xét cả từng từ và cặp từ liền nhau, chẳng hạn “not worried”. Mô hình gốc của Flask chỉ xét từng từ. Vì vậy, khi đọc số liệu, cần nhìn tên mô hình dùng làm mốc.

R1 dùng TF–IDF để tính trọng số cho từ và cặp từ. Mô hình thứ hai, **R2**, dùng MiniLM để biến đoạn văn thành một dãy số thể hiện ngữ cảnh (*embedding*). Cả hai đều dùng LR để cho điểm Stress. Nhóm lấy trung bình hai điểm theo tỷ lệ 50/50. Ví dụ, nếu hai điểm là 0,20 và 0,60, điểm chung là 0,40. Vì 0,40 cao hơn ngưỡng 0,35, mô hình báo Stress.

| Tập | Tăng macro-F1 so với R1, điểm % (khoảng 95%) | Đoạn Stress tìm được | Tỷ lệ đúng trong các đoạn báo Stress | Báo nhầm, R1 → hai LR |
|---|---:|---:|---:|---:|
| A | +2,58 [+0,97 đến +4,15] | 971/1.050 (92,5%) | 70,6% | 394 → 404 |
| anxiety | +0,33 [−2,62 đến +3,47] | 317/331 (95,8%) | 77,7% | 86 → 91 |
| assistance | +6,73 [+2,81 đến +10,94] | 86/105 (81,9%) | 68,3% | 51 → 40 |

Ở `assistance`, cách lấy trung bình tìm lại 11 đoạn Stress mà R1 bỏ sót, nhưng bỏ sót 3 đoạn R1 từng tìm đúng. Tính chung, số đoạn tìm được tăng từ 78 lên 86. Với lớp Non-stress, nó sửa 16 báo nhầm cũ và tạo 5 báo nhầm mới. Ở A và `anxiety`, mô hình tìm được nhiều đoạn Stress hơn nhưng cũng báo nhầm nhiều hơn. Riêng ở `anxiety`, mức tăng điểm nhỏ đến mức khoảng ước lượng bao gồm cả khả năng điểm giảm.

Cách lấy trung bình xử lý đúng 2/10 cặp câu thử, đều là các cặp diễn đạt stress gián tiếp. R1 đúng 3/10. Các phép thử cho thấy mô hình vẫn dễ nhầm khi câu có phủ định, khi người viết kể lại chuyện đã qua, hoặc khi người bị stress là người khác. Nhãn của các cặp câu tự viết vẫn chờ người thứ hai kiểm tra.

## Mỗi nhánh cải thiện được bao nhiêu?

Ba cột điểm dưới đây cho biết mô hình phân biệt hai nhãn tốt đến đâu. Hai cột cuối đếm số đoạn ở riêng `assistance`.

| Cấu hình | Macro-F1 A | Macro-F1 anxiety | Macro-F1 assistance | Tìm đúng / 105 Stress | Báo nhầm / 184 Non-stress |
|---|---:|---:|---:|---:|---:|
| R1 · từ và cặp từ + LR | 0,7290 | 0,7290 | 0,7200 | 78 | 51 |
| R2 · MiniLM cả đoạn + LR | 0,7485 | 0,7413 | **0,8078** | 82 | 29 |
| Ghép từ và MiniLM cả đoạn + LR | **0,7698** | 0,7693 | 0,7906 | 77 | 28 |
| Ghép thêm MiniLM từng câu + LR | 0,7694 | **0,7823** | 0,8039 | 77 | **24** |
| MiniLM cả đoạn + SVM RBF | 0,7437 | 0,7422 | 0,7897 | 76 | 27 |
| Trung bình điểm R1 và R2 | 0,7548 | 0,7323 | 0,7873 | **86** | 40 |

Mô hình ghép từ và MiniLM cả đoạn được chọn làm ứng viên chính trước khi chạy. Nó đứng đầu trên A, nhưng chỉ tìm được 77/105 đoạn Stress ở `assistance`. Thêm thông tin từ từng câu giúp giảm báo nhầm từ 28 xuống 24. R2 đạt macro-F1 cao nhất ở `assistance`, song vẫn thiếu 2 đoạn để đạt mục tiêu 84/105. Trong bốn cách thử mới ở vòng này, chỉ cách lấy trung bình R1 và R2 đạt cả mục tiêu macro-F1 so với R1 và mục tiêu recall.

## Thêm ba đặc trưng LIWC vào R1

Bổ sung ba cột có sẵn trong CSV Dreaddit (`lex_liwc_Clout`, `lex_liwc_Tone`, `lex_liwc_i`) vào TF–IDF từ và cặp từ của R1, vẫn dùng hồi quy logistic với `C=1`. Chuẩn hóa z-score từng cột LIWC trên phần fit, rồi nhân cả khối với `1/√3` để trung bình của bình phương chuẩn L2 trên phần fit xấp xỉ 1, cùng thang với vector TF–IDF chuẩn hóa L2. Giữ 5 fold ngoài theo nhóm, 3 fold theo nhóm để hiệu chỉnh sigmoid, ngưỡng 0,35 và bốn đoạn cách ly do trùng nhóm. Đối chiếu từng ID, nhóm, nhãn, cộng đồng và fold với kết quả của R1 và tổ hợp lấy trung bình 50/50 xác suất từ R1 và MiniLM + LR. [Nguồn chọn ba đặc trưng](https://aclanthology.org/D19-6213.pdf#page=8)

| Mô hình | Macro-F1 A | Macro-F1 anxiety | Macro-F1 assistance | Stress bỏ sót / 105 | Non-stress báo nhầm / 184 |
|---|---:|---:|---:|---:|---:|
| R1 · TF–IDF + LR | 0,7290 | 0,7290 | 0,7200 | 27 | 51 |
| R1 + ba đặc trưng LIWC | 0,7144 | 0,7362 | 0,7489 | 27 | 42 |
| Trung bình xác suất TF–IDF và MiniLM | 0,7548 | 0,7323 | 0,7873 | 19 | 40 |

So với R1, mức thay đổi macro-F1 tính theo điểm phần trăm là **−1,47** trên A, **+0,72** ở `anxiety` và **+2,90** ở `assistance`. Tại `assistance`, LIWC tìm lại 6 đoạn Stress và bỏ sót thêm 6 đoạn khác. Mô hình sửa 19 báo nhầm cũ và tạo 10 báo nhầm mới, giảm ròng 9. Khoảng 95% cho chênh lệch macro-F1 với R1 ở miền này là [−1,49 đến +7,13] điểm phần trăm, tính bằng bootstrap ghép cặp 1.000 lượt lấy mẫu theo nhóm bài.

So với tổ hợp MiniLM, LIWC chênh **−4,05**, **+0,38** và **−3,83** điểm phần trăm lần lượt ở A, `anxiety` và `assistance`. Tại `assistance`, LIWC bỏ sót thêm 8 đoạn và báo nhầm thêm 2 đoạn. LIWC tìm được 78/105 đoạn Stress, dưới mốc 84/105. Tổ hợp MiniLM vẫn là ứng viên phát triển.

Lần chạy dùng trực tiếp giá trị LIWC do tác giả cung cấp. Có một nhóm văn bản giống hệt nhau mang giá trị LIWC khác nhau trong CSV nguồn. Ba bản thuộc A đã được cách ly theo cách chia cũ, còn một bản nằm ở `anxiety`. Kết quả dành cho thí nghiệm trên các cột có sẵn. Muốn áp dụng cho văn bản mới, cần xác minh cách tính lại chúng từ đoạn đầu vào.

Từ thư mục gốc, chạy `.venv/bin/python -m docs.experiments.run_liwc`. Lệnh dùng `data/runs/embedding.json` làm đối chứng và ghi `data/runs/liwc.json`. Có thể tạo lại tệp đối chứng bằng `.venv/bin/python experiment.py --offline` khi dữ liệu và MiniLM đã có trên máy. [Mã thí nghiệm](experiments/run_liwc.py)

### Thay nhánh R1 trong tổ hợp MiniLM

Mỗi đoạn nhận điểm bằng trung bình 50/50 xác suất đã hiệu chỉnh của **R1 + LIWC** và **MiniLM + LR**. Dùng đúng xác suất MiniLM trên từng đoạn từ lần chạy tổ hợp cũ. Đối chiếu 2.834 đoạn theo ID, nhóm, nhãn, subreddit và fold, rồi áp dụng cùng ngưỡng 0,35.

| Miền | Macro-F1 tổ hợp cũ | Macro-F1 tổ hợp LIWC | Chênh lệch, điểm phần trăm (khoảng 95%) |
|---|---:|---:|---:|
| A | 0,7548 | 0,7311 | −2,37 [−3,79 đến −0,91] |
| anxiety | 0,7323 | 0,7445 | +1,21 [−1,55 đến +3,86] |
| assistance | 0,7873 | 0,7806 | −0,67 [−4,12 đến +2,86] |

Ở `assistance`, số đoạn Stress bị bỏ sót tăng **19 → 24** và số đoạn Non-stress bị báo nhầm giảm **40 → 36**. Tổ hợp LIWC tìm lại 2 đoạn Stress mà tổ hợp cũ bỏ sót nhưng bỏ sót thêm 7 đoạn khác. Mô hình sửa 10 báo nhầm cũ và tạo 6 báo nhầm mới. Recall giảm từ **86/105 (81,9%)** xuống **81/105 (77,1%)**, thấp hơn mốc 84/105. Tổ hợp cũ tiếp tục là ứng viên phát triển.

Khoảng 95% dùng bootstrap ghép cặp 1.000 lượt lấy mẫu theo nhóm bài. Cùng lệnh `run_liwc` ở trên ghi số liệu và xác suất của cả hai tổ hợp vào `data/runs/liwc.json`.

### Tỷ lệ 25/75 và 75/25 giữa LIWC và MiniLM

Tỷ lệ được ghi theo thứ tự **R1 + LIWC / MiniLM + LR**. Hai nhánh dùng cùng xác suất đã hiệu chỉnh theo từng đoạn. Giữ nguyên cách chia theo nhóm bài và ngưỡng 0,35.

| Tổ hợp | Macro-F1 A | Macro-F1 anxiety | Macro-F1 assistance | Tìm đúng Stress / 105 | Báo nhầm / 184 | Đạt cả hai điều kiện ở assistance |
|---|---:|---:|---:|---:|---:|---|
| R1 / MiniLM 50/50 · đối chứng cũ | 0,7548 | 0,7323 | 0,7873 | 86 | 40 | Không |
| 25/75 | 0,7470 | 0,7662 | 0,7930 | 80 | 31 | Không |
| 50/50 | 0,7311 | 0,7445 | 0,7806 | 81 | 36 | Không |
| 75/25 | 0,7234 | 0,7381 | 0,7700 | 80 | 38 | Không |

Cả hai tỷ lệ mới đều có dưới 40 báo nhầm, nhưng mỗi tỷ lệ chỉ tìm được **80/105** đoạn Stress, thiếu 4 đoạn so với mốc **84/105**. Trong ba tỷ lệ có LIWC, 25/75 đạt macro-F1 cao nhất ở cả ba miền và có ít báo nhầm nhất ở `assistance`. Tại miền này, điểm macro-F1 của 25/75 tăng từ 0,7873 lên 0,7930 so với đối chứng cũ, trong khi số đoạn Stress được tìm thấy giảm từ 86 xuống 80. Kết quả lấy từ các tập phát triển đã dùng ở các vòng trước.

## Cách đo và phạm vi kết luận

Các đoạn trích từ cùng một bài hoặc có nội dung trùng nhau được giữ chung một nhóm. Như vậy, các đoạn trùng văn bản sau khi chuẩn hóa sẽ cùng nằm bên học hoặc bên chấm. Nhóm loại bốn đoạn khỏi A vì chúng trùng nhóm với dữ liệu đánh giá. Thí nghiệm chỉ dùng phần train chính thức của Dreaddit. Tập C độc lập chưa được thu thập.

Để chạy lại sáu cấu hình, dùng `python experiment.py`. Chương trình ghi xác suất từng đoạn vào `data/runs/embedding.json`. Trên máy Linux chạy Python 3.12.14, một lượt mất khoảng 70 giây trên CPU sau khi tải xong dữ liệu. Hai lần chạy kiểm tra cho cùng tệp kết quả. [Hướng dẫn cài đặt](../README.md) · [Mã thí nghiệm](../experiment.py)

<details>
<summary>Thông số mô hình và kiểm tra xác suất</summary>

MiniLM FP32 dùng phiên bản `1110a243` và giữ nguyên trọng số. Mỗi đầu vào dài tối đa 256 token. Mô hình lấy trung bình các token có mặt theo attention mask rồi chuẩn hóa L2, cho vector 384 chiều. Với nhiều câu, nhánh ghép câu lấy giá trị lớn nhất ở từng chiều qua các vector câu rồi chuẩn hóa L2. TF–IDF dùng TF log, `min_df=2` và tối đa 5.000 đặc trưng. Các khối có cùng trọng số. LR và SVM dùng `C=1`. SVM RBF dùng `gamma=scale`.

Các mô hình cơ sở được hiệu chỉnh sigmoid trước khi lấy trung bình hai điểm. Nhóm dùng 5 phần theo nhóm để chấm A và 3 phần trong mỗi lượt học để hiệu chỉnh. Hai mô hình đối chứng cho cùng ID, nhóm, phần chia, nhãn và quyết định trên 2.834 đoạn như lần chạy trước.

Ở cả ba tập, cách lấy trung bình đạt recall ≥ 80% và precision ≥ 55%. Sai lệch hiệu chỉnh ECE tính trên 5 khoảng đạt ≤ 0,10. Brier cũng thấp hơn mô hình luôn đoán cùng tỷ lệ Stress đã thấy khi học. Brier đo sai số của xác suất dự đoán, càng thấp càng tốt. Brier lần lượt là 0,1486 trên A, 0,1393 trên `anxiety` và 0,1332 trên `assistance`.

</details>
