# Hướng đi và kết quả chốt để viết báo cáo

Cập nhật ngày 16/11/2026. Nguồn: notebook [03](../03_modeling.ipynb), [bảng nested CV](../artifacts/cost_sensitive/nested_summary.csv) và [bảng lựa chọn cuối](../artifacts/cost_sensitive/final_policies.csv) của lần chạy bằng Python 3.14.3, scikit-learn 1.8.0. Bản ngày 15/11/2026 (EMC 0,555467; ngưỡng 0,344288) thuộc lần chạy bằng Python 3.11 và **không còn dùng**.

## 1. Bài toán và quyết định vận hành

Phân loại sản phẩm Pass/Fail từ dữ liệu SECOM; Fail = 1, Pass = 0. Timestamp không được đưa vào mô hình. Sản phẩm dự đoán Pass được cho qua theo quy trình hiện có; sản phẩm dự đoán Fail được **cảnh báo, giữ lại và chuyển kỹ sư kiểm tra, xác nhận**. Hệ thống không tự loại sản phẩm.

Mục tiêu là giảm thiệt hại do phân loại sai, với **chi phí giả định**:

| Trường hợp | Ý nghĩa | Chi phí |
|---|---|---:|
| TN | Sản phẩm tốt, không cảnh báo | 0 |
| TP | Sản phẩm lỗi được cảnh báo đúng | 0 |
| FP | Sản phẩm tốt bị cảnh báo nhầm (một lần kỹ sư kiểm tra) | 1 |
| FN | Sản phẩm lỗi bị cho qua | 10 |

`EMC = (FP + 10 × FN) / N`, với `N = TP + FP + FN + TN`.

Hệ số 10 là giả định của nhóm, chưa phải dữ liệu chi phí doanh nghiệp. Quy ước TP = 0 không tính công kiểm tra cảnh báo đúng; đây là một hạn chế cần nêu. Trong notebook, kịch bản tương ứng là **`emc_r10`**.

## 2. Phương pháp thực hiện trong 03

- Dữ liệu: 1.567 sản phẩm, 590 đặc trưng. Chia stratified 80/20, seed 42.
- Train: **1.253 mẫu, 1.170 Pass và 83 Fail**. Holdout: **314 mẫu, 293 Pass và 21 Fail**; 03 không dùng holdout để lựa chọn. Policy cuối được đánh giá trên holdout ở notebook 05.
- Pipeline: MissingRateSelector(0.70) → SimpleImputer(median) → VarianceThreshold(0) → StandardScaler → SelectKBest(f_classif) → classifier. Mọi bước được fit trong phần train của mỗi fold.
- Thử **9 cấu hình LR và 12 cấu hình RF**, đều dùng `class_weight="balanced"`.
- Trong vòng lựa chọn, lấy score OOF cho từng cấu hình. Với mỗi ngưỡng, tính FP, FN và EMC. Chọn ngưỡng rẻ nhất của từng cấu hình, sau đó chọn cấu hình rẻ nhất. Nếu hòa chi phí, ưu tiên ít cảnh báo hơn, sau đó ngưỡng cao hơn, rồi candidate ID.
- Dùng **nested CV: 5 fold ngoài, 3 fold trong** để đánh giá quy trình lựa chọn.
- Cuối cùng, dùng OOF 5-fold trên toàn bộ train để chọn policy cuối và fit lại pipeline trên train. Điểm ở bước này dùng để lựa chọn, không thay cho kết quả nested CV.

## 3. Kết quả nested CV để đưa vào báo cáo

Các dòng sau lấy từ `nested_summary.csv`, lọc **`scenario = emc_r10`**. Đây là số đếm gộp dự đoán vòng ngoài trên 1.253 mẫu train, không phải kết quả test trên 314 mẫu.

| Quy trình | TP | FP | FN | TN | EMC ↓ | Precision | Recall Fail | F1 | BER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR tinh chỉnh riêng | 40 | 277 | 43 | 893 | 0,564246 | 0,126183 | 0,481928 | 0,200000 | 0,377412 |
| RF tinh chỉnh riêng | 43 | 340 | 40 | 830 | 0,590583 | 0,112272 | 0,518072 | 0,184549 | 0,386263 |
| Chọn LR/RF theo chi phí (`cost_selected`) | 43 | 340 | 40 | 830 | **0,590583** | 0,112272 | 0,518072 | 0,184549 | 0,386263 |
| Luôn cho qua | 0 | 0 | 83 | 1.170 | 0,662410 | 0 | 0 | 0 | 0,5 |
| Cảnh báo tất cả | 83 | 1.170 | 0 | 0 | 0,933759 | 0,066241 | 1 | 0,124251 | 0,5 |

Với `cost_selected`: `EMC = (340 + 10 × 40) / 1253 = 740 / 1253 ≈ 0,590583`, tương đương khoảng 590,58 đơn vị chi phí trên 1.000 sản phẩm. So với luôn cho qua, tổng chi phí giả định giảm từ 830 xuống 740, tức khoảng **10,84%**. Đây là mức giảm quan sát trong CV theo giả định, chưa phải mức tiết kiệm tiền thực tế.

**Cần nói rõ:** trong lần chạy này, quy trình chỉ tinh chỉnh LR có EMC vòng ngoài **thấp hơn** quy trình `cost_selected` (0,564246 so với 0,590583). Ở mọi fold ngoài, vòng trong của `cost_selected` đều chọn RF, nên hai dòng RF và `cost_selected` trùng nhau. RF bắt nhiều lỗi hơn (bỏ sót 40/83 so với 43/83 của LR) nhưng cảnh báo nhầm nhiều hơn (340 so với 277). Chênh lệch giữa các quy trình nhỏ so với dao động giữa các fold, nên không kết luận họ mô hình nào tốt hơn chắc chắn.

## 4. Policy cuối được chọn

Lấy từ `final_policies.csv`, lọc `scenario = emc_r10` và `selection_scope = cost_selected`:

| Thuộc tính | Giá trị |
|---|---|
| Candidate ID | `rf_k80_d5_leaf5` |
| Mô hình | RandomForestClassifier |
| Số cây | 200 |
| Độ sâu tối đa | 5 |
| Số mẫu tối thiểu mỗi lá | 5 |
| Trọng số lớp | `balanced` |
| SelectKBest | 80 đặc trưng |
| Ngưỡng | **0,367985** |

Dùng đúng pipeline đã fit: **score Fail ≥ 0,367985 → cảnh báo, kỹ sư kiểm tra; score thấp hơn → cho qua**. Score chưa được xác nhận là xác suất đã hiệu chỉnh.

Trên OOF dùng để chọn cuối: TP = 33, FP = 135, FN = 50, TN = 1.035. EMC = `(135 + 10 × 50) / 1253` = **0,506784**. Đây là điểm lựa chọn, có thể lạc quan. **Dùng 0,590583 từ nested CV khi báo cáo hiệu quả quy trình.**

Policy LR tốt nhất của cùng kịch bản (đối chứng ở notebook 05): `lr_k40_c10`, ngưỡng 0,623843, EMC trên OOF 0,532322.

## 5. Các phần khác của đồ án

- Kết quả trên test (3 mức model / system / industrial): notebook 05, bảng `artifacts/results/test_*.csv`.
- Feature engineering (ablation): notebook 04, bảng `artifacts/results/feature_engineering_ablation.csv`.
- Kiến trúc, demo, human-in-the-loop: notebook 06 và `app/dashboard.py`.
- Reliability, robustness theo thời gian, safety, limitations, giám sát drift: notebook 07.

Lấy số của các phần này từ output và file CSV sau khi chạy lại các notebook; file này chỉ chứa số của 03.

## 6. Đoạn kết luận có thể dùng trong báo cáo (phần 03)

> Với giả định một cảnh báo nhầm tốn 1 đơn vị (một lần kỹ sư kiểm tra) và bỏ sót một sản phẩm lỗi tốn 10 đơn vị, nhóm tối thiểu hóa EMC = (FP + 10FN)/N. Cấu hình và ngưỡng được lựa chọn bằng dự đoán OOF, còn hiệu quả của toàn bộ quy trình được đánh giá bằng nested CV 5 fold ngoài và 3 fold trong trên 1.253 mẫu train. Quy trình chọn LR/RF theo chi phí đạt EMC 0,590583 đơn vị/sản phẩm, giảm khoảng 10,84% so với phương án luôn cho qua theo cùng giả định, nhưng vẫn bỏ sót 40/83 sản phẩm lỗi và có 340 cảnh báo nhầm; quy trình chỉ dùng Logistic Regression đạt EMC 0,564246 trong cùng phép đánh giá. Policy cuối được chọn trên OOF toàn train là Random Forest 200 cây, độ sâu tối đa 5, chọn 80 đặc trưng, ngưỡng 0,367985. Các kết quả phản ánh hiệu quả thực nghiệm dưới ma trận chi phí giả định, chưa chứng minh mức tiết kiệm thực tế hoặc đáp ứng yêu cầu triển khai doanh nghiệp.

## 7. Tái lập và nguồn số liệu

- [Hướng dẫn chạy notebook 03](../docs/HUONG_DAN_03_MODELING.md), [quy ước chi phí](../docs/QUY_UOC_CHI_PHI_DA_CHOT.md).
- [nested_summary.csv](../artifacts/cost_sensitive/nested_summary.csv): dùng để báo cáo chất lượng quy trình.
- [final_policies.csv](../artifacts/cost_sensitive/final_policies.csv): cấu hình/ngưỡng cuối và điểm lựa chọn.
- [run_metadata.json](../artifacts/cost_sensitive/run_metadata.json): seed, phiên bản thư viện, giả định và cấu hình đã chạy.
- Kết quả phụ thuộc phiên bản thư viện: lần chạy bằng Python 3.11 / scikit-learn 1.9.1 trước đây cho policy và số khác. Dùng đúng các phiên bản ghi trong `requirements.txt`.
