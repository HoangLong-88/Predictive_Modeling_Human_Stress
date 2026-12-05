# Ba hướng cải tiến mô hình nhận diện biểu hiện stress trên Dreaddit

**Kết quả ngày 05/12/2026.** Nhóm đã thử 26 cấu hình theo ba hướng. Trên cộng đồng `assistance`, mô hình Flask gốc tìm đúng **74/105** đoạn Stress và báo nhầm **52** đoạn. Mô hình tốt ở vòng trước tìm đúng **86**, báo nhầm **40**. Ở vòng này, **E10 tìm đúng 87, báo nhầm 24**. So với vòng trước, mức tăng lớn nhất là giảm **16/40 báo nhầm (40%)**, đồng thời tìm thêm một đoạn Stress.

**Cập nhật trên 715 đoạn test chính thức.** Sau vòng phát triển, nhóm huấn luyện lại cả 26 cấu hình trên 2.838 đoạn train. Ở ngưỡng 0,50, C3 đạt 72,57, M4 đạt 76,00, E4 đạt 81,24 và E10 đạt 82,06 điểm Macro-F1 trên 100. So với Flask gốc, E10 tìm thêm 25 đoạn Stress (284 → 309) và giảm 45 báo nhầm (113 → 68). [Bảng test chính thức ở cả hai ngưỡng](KET_QUA_TEST_715.md)

## Thử nghiệm trên tập phát triển đo điều gì?

Mỗi đầu vào là một đoạn tiếng Anh từ Reddit. Mô hình dự đoán người viết có biểu lộ stress trong đoạn đó hay không. Ví dụ, “Tôi lo đến mất ngủ vì thứ Sáu phải trả tiền nhà” và “Tuần trước tôi lo tiền nhà, giờ trả xong nên đã nhẹ nhõm” cùng nói về tiền và lo lắng. Muốn phân loại đúng cả hai, mô hình cần nhận ra **ai đang lo, vào lúc nào và tình huống đã được giải quyết chưa**.

Nhóm dùng **2.042 đoạn từ 8 cộng đồng** làm tập A. Để chấm trên A, nhóm chia các bài đăng thành 5 phần, luân phiên học trên 4 phần và dự đoán phần còn lại. Sau đó, nhóm học trên toàn bộ A và đánh giá ở hai cộng đồng giữ riêng: **503 đoạn** ở `anxiety` và **289 đoạn** ở `assistance`. Tất cả số liệu dưới đây dùng cùng ngưỡng dự đoán **0,35**.

Ở `assistance`, người gán nhãn xác định **105 đoạn Stress** và **184 đoạn Non-stress**. Mục tiêu là tìm đúng ít nhất **84/105** đoạn Stress và giảm số đoạn Non-stress bị báo nhầm. **Macro-F1** cho hai nhãn trọng số ngang nhau, có tính cả bỏ sót và báo nhầm. Bảng trình bày điểm này trên thang 100.

## Kết quả trên cùng dữ liệu

| Phiên bản | Macro-F1 trên A | Macro-F1 trên anxiety | Macro-F1 trên assistance | Tìm đúng Stress ở assistance (trên 105) | Báo nhầm ở assistance (trên 184) |
|---|---:|---:|---:|---:|---:|
| Naive Bayes đời đầu | 73,71 | 73,35 | 67,59 | 65 | 48 |
| Logistic Regression của Flask gốc | 72,44 | 75,15 | 70,07 | 74 | 52 |
| Vòng trước · R1 (từ và cặp từ) | 72,90 | 72,90 | 72,00 | 78 | 51 |
| Vòng trước · R2 (MiniLM) | 74,85 | 74,13 | 80,78 | 82 | 29 |
| Vòng trước · trung bình R1 và R2 (`mean_lr`) | 75,48 | 73,23 | 78,73 | 86 | 40 |
| Vòng trước · stacking (học cách kết hợp hai điểm) | 77,15 | 78,82 | 79,88 | 75 | 23 |
| Vòng trước · đặc trưng ngôn ngữ LIWC + MiniLM (25/75) | 74,70 | 76,62 | 79,30 | 80 | 31 |
| Nhánh 1 · C3 | 71,81 | 72,51 | 73,18 | 81 | 51 |
| Nhánh 2 · M4 | 75,95 | 73,85 | 80,92 | 84 | 31 |
| Nhánh 3 · E4 | 80,48 | 81,07 | 82,72 | 86 | 28 |
| Nhánh 3 · E10 | 80,63 | 79,82 | 84,48 | 87 | 24 |

Hai dòng đầu là cấu hình gốc được huấn luyện lại và hiệu chỉnh theo cùng quy trình đánh giá. Nhóm dùng `mean_lr` làm mốc so với vòng trước vì nó đã vượt mục tiêu 84/105. Các chênh lệch dưới đây được tính trước khi làm tròn.

## Từng nhánh đã thử gì và thu được gì?

### Nhánh 1 · Bổ sung dấu hiệu ngay trong câu chữ (7 cấu hình)

Nhóm thử thay cách tính trọng số từ, thêm cụm ký tự và đếm các dấu hiệu như từ phủ định, đại từ ngôi thứ nhất và từ chỉ quá khứ. **C3** kết hợp các dấu hiệu đó với từ và cặp từ. Chẳng hạn, “I was worried” và “I am worried” có chung từ *worried*, nhưng khác dấu hiệu thời gian.

Trên `assistance`, C3 tăng **3,11 điểm Macro-F1** và tìm thêm **7 đoạn Stress** so với Flask gốc. So với R1, C3 tìm thêm **3 đoạn** với cùng **51 báo nhầm**. Tuy nhiên, C3 còn thiếu 3 đoạn để đạt mục tiêu 84/105, và điểm trên A cùng `anxiety` đều giảm so với R1.

### Nhánh 2 · Giữ MiniLM, đổi cách dùng thông tin từng câu (8 cấu hình)

MiniLM chuyển văn bản thành một dãy số biểu diễn ý nghĩa. Nhóm giữ nguyên bộ mã hóa này, thử đọc riêng từng câu rồi tổng hợp lại, và thay bộ phân loại phía sau. **M4** dùng mô hình cây kết hợp thông tin từ vựng, toàn đoạn và từng câu. Cách này cho phép một câu thể hiện căng thẳng vẫn có ảnh hưởng dù phần còn lại chủ yếu kể bối cảnh.

Trên `assistance`, M4 tăng **10,84 điểm Macro-F1** so với Flask gốc và **2,19 điểm** so với `mean_lr`. So với `mean_lr`, số báo nhầm giảm **40 → 31**, nhưng số đoạn Stress tìm đúng cũng giảm **86 → 84**. M4 vừa đủ mục tiêu.

### Nhánh 3 · Kết hợp ngữ nghĩa, cảm xúc và từ vựng (11 cấu hình)

Nhóm dùng **BGE** để biểu diễn ý nghĩa và **GoEmotions** để ước lượng các cảm xúc như lo lắng, sợ hãi hoặc nhẹ nhõm. Hai bộ mã hóa giữ nguyên trọng số. **E4** đưa các đặc trưng này cùng thông tin từ vựng vào hồi quy logistic. **E10** kết hợp điểm của sáu mô hình.

- **E4** tăng **12,65 điểm Macro-F1** trên `assistance` so với Flask gốc. So với `mean_lr`, E4 tìm đúng cùng **86 đoạn** và bớt **12 báo nhầm**. E4 còn xử lý đúng **9/10 cặp câu tự viết**, gồm cả hai vế của ví dụ tiền nhà, trong khi `mean_lr` đúng **2/10**.
- **E10** tăng **14,40 điểm Macro-F1** trên `assistance` so với Flask gốc và **16,88 điểm** so với Naive Bayes đời đầu. So với `mean_lr`, E10 tăng trên cả ba miền: **5,14 điểm** trên A, **6,59 điểm** ở `anxiety` và **5,75 điểm** ở `assistance`. So với stacking cũ, E10 tìm thêm **12 đoạn Stress** với **1 báo nhầm tăng thêm**. So với tổ hợp LIWC + MiniLM 25/75, E10 tìm thêm **7 đoạn** và bớt **7 báo nhầm**.

## Bước tiếp theo nhóm nên chốt

1. **Lưu ba nhánh thành một commit thí nghiệm.** Đưa mã chạy, kiểm thử và cả hai bảng kết quả vào danh sách tệp Git theo dõi. Bảng phát triển đo khả năng chuyển giữa các cộng đồng. Bảng 715 đoạn so với hai mô hình gốc trên tập test chính thức. Tập C ngoài Reddit vẫn cần được đánh giá riêng.
2. **Chạy lại E4 và E10 theo cách demo sẽ nhận văn bản.** Trong lần kiểm tra 5 đoạn gần ngưỡng 0,35 nhất của hai cộng đồng giữ riêng, E4 đổi nhãn ở 2 đoạn khi chỉ thay cách mã hóa GoEmotions từ theo lô sang từng đoạn. Đây là 5 trường hợp được chọn vì sát ngưỡng. Hãy cố định phiên bản bộ mã hóa, tạo lại đặc trưng khi nội dung thay đổi và đo trên toàn bộ tập phát triển ở ngưỡng 0,35. Nếu thử ngưỡng tự chọn, cần chọn ngưỡng chỉ từ phần huấn luyện bên trong mỗi lượt đánh giá.
3. **Chốt một ứng viên trước khi đánh giá độc lập.** Đối chiếu lại số đoạn tìm đúng, số báo nhầm, 10 cặp câu và thời gian xử lý một đoạn. E4 đáng thử cho demo nhờ một bộ phân loại cuối và 9/10 cặp đúng. E10 là mốc cần so về khả năng giảm báo nhầm. Sau khi chọn, khóa mô hình và ngưỡng rồi chấm một lần trên tập C khi có dữ liệu độc lập đã gán nhãn.

Các bảng đầy đủ và cấu hình từng mô hình nằm trong [báo cáo ba nhánh](IMPROVEMENTS.md) và [báo cáo các vòng trước](EMBEDDING.md).
