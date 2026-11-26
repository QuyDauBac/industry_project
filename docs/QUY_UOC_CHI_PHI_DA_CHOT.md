# Quy ước chi phí đã chốt

Ngày chốt: 16/11/2026. Thay thế bản ngày 15/11/2026 (bản đó giả định loại/tiêu hủy ngay sản phẩm dự đoán Fail, không kiểm tra lại).

## Quy trình vận hành dùng cho đồ án

- Dự đoán Pass (score < ngưỡng): cho qua theo quy trình kiểm tra hiện có.
- Dự đoán Fail (score ≥ ngưỡng): hệ thống **cảnh báo, giữ sản phẩm và chuyển kỹ sư kiểm tra**. Kỹ sư xác nhận Fail thì sản phẩm được giữ lại xử lý; kỹ sư bác bỏ cảnh báo thì sản phẩm được cho qua.
- Hệ thống không tự loại sản phẩm. Nhãn thực tế Pass/Fail dùng để đánh giá.

## Bảng chi phí giả định

Quy ước Fail = 1, Pass = 0.

| Trường hợp | Ý nghĩa | Chi phí |
|---|---|---:|
| TN | Sản phẩm tốt, không cảnh báo | 0 |
| TP | Sản phẩm lỗi được cảnh báo đúng, kỹ sư xác nhận | 0 |
| FP | Sản phẩm tốt bị cảnh báo nhầm: tốn một lần kỹ sư kiểm tra | 1 |
| FN | Sản phẩm lỗi không bị cảnh báo, bị cho qua | 10 |

Chi phí tổng: `FP + 10 × FN`.

Chi phí trung bình: **`EMC = (FP + 10 × FN) / N`**, với `N = TP + TN + FP + FN`.

Một đơn vị là chi phí giả định của một lần kiểm tra cảnh báo nhầm. FN = 10 nghĩa là thiệt hại bỏ sót một sản phẩm lỗi được giả định cao gấp 10 lần. **Đây là giả định của nhóm, không phải số liệu chi phí của doanh nghiệp**; SECOM không có dữ liệu chi phí.

**Hạn chế của quy ước TP = 0:** kỹ sư cũng phải kiểm tra các cảnh báo đúng, nhưng công đó không được tính trong EMC. Tải kiểm tra thật là TP + FP và được báo riêng ở notebook 05. Họ kịch bản `review_r*` trong 03 tính cả phần này (TP = 1) và được giữ để đối chiếu.

## Hướng lựa chọn mô hình và ngưỡng

Kết quả để báo cáo là notebook 03, kịch bản `emc_r10`. Chọn cấu hình và ngưỡng theo EMC thấp nhất trên OOF của train; đánh giá toàn bộ quy trình bằng nested CV; đánh giá policy cuối trên test ở notebook 05. AP, Precision, Recall, BER và ma trận nhầm lẫn dùng để giải thích kết quả. Không tối ưu ngưỡng trên tập test.

## Cấu hình và ngưỡng cuối đã chọn trong 03

Nguồn: `artifacts/cost_sensitive/final_policies.csv` và `nested_summary.csv` của lần chạy bằng Python 3.14.3, scikit-learn 1.8.0.

- Dòng kết quả: `scenario = emc_r10`, `selection_scope = cost_selected`.
- Mô hình: Random Forest, `class_weight="balanced"`, 200 cây, `max_depth=5`, `min_samples_leaf=5`; pipeline chọn 80 đặc trưng bằng SelectKBest sau bốn bước tiền xử lý.
- Candidate ID: `rf_k80_d5_leaf5`.
- Ngưỡng: **0,367985**. Dùng đúng pipeline này: score Fail ≥ ngưỡng thì cảnh báo, nhỏ hơn ngưỡng thì cho qua.
- Điểm OOF dùng để lựa chọn: FP = 135, FN = 50, N = 1.253; EMC = `(135 + 10 × 50) / 1253` = **0,506784**.
- Điểm đánh giá quy trình bằng nested CV: FP = 340, FN = 40, N = 1.253; EMC = `(340 + 10 × 40) / 1253` = **0,590583**.

Khi viết báo cáo về chất lượng quy trình lựa chọn, dùng **0,590583 từ nested CV**; điểm 0,506784 là điểm đã được dùng để lựa chọn, có thể lạc quan. Nested CV đánh giá quy trình lựa chọn, mỗi fold có thể có cấu hình/ngưỡng khác nhau; không phải mọi dự đoán vòng ngoài đều dùng ngưỡng cuối 0,367985.

Trong nested CV của lần chạy này, quy trình chỉ tinh chỉnh Logistic Regression có EMC 0,564246, thấp hơn quy trình `cost_selected` (0,590583). Policy cuối vẫn là kết quả của quy tắc đặt trước (chi phí OOF thấp nhất), không chọn lại theo điểm vòng ngoài.

Xem [bản tổng hợp dành cho người viết báo cáo](../report/ket_luan_chi_phi_emc_r10.md) và [hướng dẫn notebook 03](HUONG_DAN_03_MODELING.md).
