# Chấm ba nhánh cải tiến trên 715 đoạn test chính thức của Dreaddit

Ngày 05/12/2026. Nhóm đã chấm 26 cấu hình mới và hai mô hình gốc trên cùng 715 đoạn gồm 369 đoạn Stress và 346 đoạn Non-stress.

**Kết quả của E10 ở ngưỡng 0,50.** Mô hình đạt 82,06 điểm Macro-F1 trên 100, cao hơn Naive Bayes 10,94 điểm và cao hơn Logistic Regression 9,90 điểm. E10 tìm đúng 309/369 đoạn Stress và báo nhầm 68/346 đoạn Non-stress.

## So cùng ngưỡng 0,50 với hai mô hình ban đầu

Nhóm dùng 0,50 vì đây là ngưỡng tái tạo đúng quyết định của hai mô hình gốc. Bốn dòng C3, M4, E4 và E10 là những cấu hình đã nêu trong bản tóm tắt phát triển trước khi chấm test. Macro-F1 cho hai nhãn trọng số ngang nhau. Các cột Δ là chênh lệch điểm trên thang 100, tính trước khi làm tròn.

| Mô hình | Accuracy (%) | Macro-F1 / 100 | Δ F1 so NB | Δ F1 so LR | Stress tìm đúng | Stress bỏ sót | Báo nhầm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Bayes gốc | 71,89 | 71,13 | — | — | 315 | 54 | 147 |
| Logistic Regression của Flask | 72,31 | 72,17 | — | — | 284 | 85 | 113 |
| Nhánh 1 · C3 | 72,73 | 72,57 | +1,44 | +0,40 | 287 | 82 | 113 |
| Nhánh 2 · M4 | 76,22 | 76,00 | +4,87 | +3,83 | 307 | 62 | 108 |
| Nhánh 3 · E4 | 81,26 | 81,24 | +10,11 | +9,07 | 303 | 66 | 68 |
| Nhánh 3 · E10 | 82,10 | 82,06 | +10,94 | +9,90 | 309 | 60 | 68 |

So với Flask, C3 tìm thêm 3 đoạn Stress và giữ nguyên 113 báo nhầm. M4 tìm thêm 23 đoạn và giảm 5 báo nhầm. E10 tìm thêm 25 đoạn và giảm 45 báo nhầm. So với Naive Bayes, E10 giảm 79 báo nhầm nhưng bỏ sót thêm 6 đoạn Stress.

Nếu nhìn lại toàn bộ cấu hình sau khi chấm, mức Macro-F1 cao nhất ở ngưỡng 0,50 trong từng nhánh là **74,00** (C5), **78,40** (M7) và **82,06** (E9 và E10 đồng điểm). Phụ lục ghi đủ 26 cấu hình.

## So cùng ngưỡng 0,35 của các vòng phát triển

Cả sáu mô hình trong bảng đều dùng 0,35. Việc hạ ngưỡng cho thấy mức đánh đổi giữa tìm thêm đoạn Stress và báo nhầm.

| Mô hình | Accuracy (%) | Macro-F1 / 100 | Δ F1 so NB | Δ F1 so LR | Stress tìm đúng | Stress bỏ sót | Báo nhầm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Bayes gốc | 65,73 | 61,05 | — | — | 359 | 10 | 235 |
| Logistic Regression của Flask | 68,11 | 64,94 | — | — | 351 | 18 | 210 |
| Nhánh 1 · C3 | 70,77 | 69,35 | +8,30 | +4,41 | 330 | 39 | 170 |
| Nhánh 2 · M4 | 74,27 | 73,13 | +12,08 | +8,19 | 339 | 30 | 154 |
| Nhánh 3 · E4 | 79,86 | 79,42 | +18,37 | +14,47 | 338 | 31 | 113 |
| Nhánh 3 · E10 | 78,32 | 77,69 | +16,65 | +12,75 | 340 | 29 | 126 |

## Kiểm tra độ vững của kết quả

Có ba đoạn test trùng văn bản với train sau khi chuẩn hóa chữ thường và khoảng trắng. Hai tập có 0 mã bài đăng trùng nhau. Bảng dưới dùng 712 đoạn sau khi loại ba đoạn trùng, giữ nguyên dự đoán và ngưỡng 0,50.

| Mô hình | Accuracy (%) | Macro-F1 / 100 | Δ F1 so NB | Δ F1 so LR | Stress tìm đúng | Stress bỏ sót | Báo nhầm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Bayes gốc | 72,05 | 71,27 | — | — | 315 | 52 | 147 |
| Logistic Regression của Flask | 72,47 | 72,32 | — | — | 284 | 83 | 113 |
| Nhánh 1 · C3 | 72,89 | 72,73 | +1,46 | +0,41 | 287 | 80 | 113 |
| Nhánh 2 · M4 | 76,40 | 76,17 | +4,90 | +3,85 | 307 | 60 | 108 |
| Nhánh 3 · E4 | 81,32 | 81,30 | +10,02 | +8,97 | 302 | 65 | 68 |
| Nhánh 3 · E10 | 82,16 | 82,13 | +10,85 | +9,80 | 308 | 59 | 68 |

Khoảng 95% cho chênh lệch Macro-F1 trên 715 đoạn ở ngưỡng 0,50 được tính bằng 1.000 lượt bootstrap ghép cặp, lấy mẫu theo nhóm bài đăng và nội dung trùng. Khoảng chứa 0 cho thấy dữ liệu còn tương thích với cả hai chiều chênh lệch.

| Cấu hình | Δ so với NB [khoảng 95%] | Δ so với LR [khoảng 95%] |
|---|---:|---:|
| Nhánh 1 · C3 | +1,44 [−1,24 đến +4,20] | +0,40 [−1,88 đến +2,63] |
| Nhánh 2 · M4 | +4,87 [+1,49 đến +7,99] | +3,83 [+0,54 đến +6,70] |
| Nhánh 3 · E4 | +10,11 [+6,55 đến +13,32] | +9,07 [+5,98 đến +12,09] |
| Nhánh 3 · E10 | +10,94 [+7,62 đến +14,25] | +9,90 [+6,88 đến +12,93] |

## Cách chấm và tái lập

- Hai mô hình gốc được nạp từ các tệp đã lưu. Ma trận nhầm lẫn của cả hai khớp với kết quả lịch sử trên cả 715 và 712 đoạn. [Kết quả gốc](../model/metrics.json)
- Nhóm huấn luyện lại 26 cấu hình trên toàn bộ 2.838 đoạn train chính thức để so với hai mô hình gốc. Mỗi bộ phân loại mới được hiệu chỉnh xác suất bằng ba phần chia theo nhóm bài và văn bản trùng trong train. Các mã hóa MiniLM, BGE và GoEmotions giữ nguyên trọng số. Cấu hình, cách kết hợp điểm và hai ngưỡng được cố định trước khi xem kết quả.
- Đây là dự đoán theo lô. Train và test được mã hóa trong hai lượt riêng. GoEmotions lượng tử hóa có thể cho điểm khác khi demo nhận từng đoạn. Tập C độc lập vẫn chưa được chấm.
- Dùng môi trường thí nghiệm của dự án với dữ liệu và ba encoder đã tải cục bộ. Từ thư mục gốc, chạy `.venv/bin/python -m docs.experiments.run_official_test`. [Mã chạy](experiments/run_official_test.py) · [Kết quả, xác suất từng đoạn và mã băm](../data/runs/official_test_715.json)

## Phụ lục · Toàn bộ 26 cấu hình trên 715 đoạn

Các dòng giữ thứ tự định nghĩa trong từng nhánh. Bảng chính ưu tiên các ứng viên đã chọn khi đánh giá phát triển.

| Cấu hình | Macro-F1 ở 0,50 | Macro-F1 ở 0,35 | Stress tìm đúng ở 0,50 | Báo nhầm ở 0,50 |
|---|---:|---:|---:|---:|
| `C1_nblr_norm` | 72,34 | 69,23 | 281 | 109 |
| `C2_bns_lr` | 70,43 | 67,50 | 282 | 123 |
| `C3_rich_lexical_lr` | 72,57 | 69,35 | 287 | 113 |
| `C4_subspace_nblr` | 73,26 | 67,88 | 291 | 112 |
| `C5_cnb_cal` | 74,00 | 71,18 | 290 | 106 |
| `C6_classical_blend` | 73,71 | 69,06 | 290 | 108 |
| `C6_classical_logit_blend` | 73,57 | 69,23 | 289 | 108 |
| `M1_swem_fusion_lr` | 77,41 | 74,32 | 297 | 89 |
| `M1_cal_ablation_ensFalse` | 77,55 | 74,42 | 298 | 89 |
| `M2_mil_dense_svm` | 77,50 | 73,58 | 304 | 95 |
| `M3_widemlp_hybrid` | 78,23 | 74,06 | 303 | 89 |
| `M4_gbdt_dense` | 76,00 | 73,13 | 307 | 108 |
| `M5_minilm_diverse_mean` | 77,64 | 72,64 | 304 | 94 |
| `M6_minilm_diverse_logit` | 77,64 | 73,48 | 304 | 94 |
| `M7_minilm_recall_blend` | 78,40 | 72,58 | 299 | 84 |
| `E1_bge_lr` | 80,92 | 76,32 | 309 | 76 |
| `E2_goemo_lr` | 78,20 | 76,10 | 307 | 93 |
| `E3_lexical_goemo_lr` | 79,35 | 75,86 | 308 | 86 |
| `E4_bge_goemo_fusion_lr` | 81,24 | 79,42 | 303 | 68 |
| `E5_bge_goemo_svm` | 81,24 | 78,88 | 303 | 68 |
| `E6_bge_goemo_gbdt` | 80,94 | 76,84 | 306 | 73 |
| `E7_bge_r1_mean` | 78,42 | 73,88 | 296 | 81 |
| `E8_lexgoemo_bge_mean` | 80,93 | 76,87 | 308 | 75 |
| `E9_tri_view_mean` | 82,06 | 77,36 | 309 | 68 |
| `E10_tri_view_logit` | 82,06 | 77,69 | 309 | 68 |
| `E11_all_encoders_blend` | 81,92 | 77,87 | 310 | 70 |
