# Phân tích và dự đoán lỗi trong quá trình sản xuất bán dẫn (SECOM)

Đồ án cuối kỳ môn **Ứng dụng AI trong công nghiệp**.
Dataset SECOM: 1567 mẫu, 590 đặc trưng, nhãn Pass/Fail, có timestamp. Bài toán: classification.

Mỗi notebook ứng với một giai đoạn của lifecycle 8 bước (Problem Definition → Data Understanding → Data Preparation → Method Selection → Model Development → Evaluation → Deployment → Monitoring and Improvement). Notebook sau nạp lại kết quả notebook trước đã lưu trong `artifacts/`, không import notebook khác.

## Quyết định đã chốt — 16/11/2026

- **Quy trình vận hành:** mô hình chỉ **cảnh báo**; mọi sản phẩm bị cảnh báo đều do **kỹ sư kiểm tra và xác nhận** trước khi có hành động. Hệ thống không tự loại sản phẩm.
- **Chi phí giả định** (đơn vị tương đối, không phải số liệu doanh nghiệp): **TN = TP = 0, FP = 1, FN = 10**; tối ưu `EMC = (FP + 10 × FN) / N`. Kịch bản `emc_r10` trong notebook 03. Xem [quy ước chi phí](docs/QUY_UOC_CHI_PHI_DA_CHOT.md).
- **Policy cuối:** Random Forest `rf_k80_d5_leaf5`, ngưỡng **0,367985**. Điểm đánh giá quy trình bằng nested CV: **EMC = 0,590583**; điểm OOF dùng để lựa chọn: 0,506784. Số liệu chi tiết: [report/ket_luan_chi_phi_emc_r10.md](report/ket_luan_chi_phi_emc_r10.md).
- **Feature engineering:** thử ba bước (missing indicator, biến đổi cột lệch, gộp cột tương quan) dưới dạng ablation trên CV của train ở notebook 04; chỉ đưa vào pipeline nếu vượt quy tắc đặt trước.
- **Pipeline tiền xử lý:** định nghĩa một lần trong `secom_utils.make_preprocessing_steps`; notebook 02, pipeline mô hình (03) và ablation (04) đều gọi hàm này.
- **Bộ số chuẩn:** lần chạy bằng Python 3.14.3, scikit-learn 1.8.0 (xem `artifacts/cost_sensitive/run_metadata.json`). Khác phiên bản thư viện có thể cho số khác.

## Cấu trúc thư mục

```
industry_project/
├── data/secom/                    # secom.data, secom_labels.data (có trong repo)
├── artifacts/
│   ├── cost_sensitive/            # policy, mô hình, bảng nested CV của notebook 03
│   └── results/                   # bảng kết quả .csv của notebook 04, 05, 06, 07
├── figures/                       # hình chèn vào báo cáo (fig_<số notebook>_*.png)
├── docs/                          # quy ước chi phí, hướng dẫn notebook 03
├── report/                        # ghi chép kết quả để viết báo cáo
├── slides/                        # slide
├── app/dashboard.py               # dashboard hỗ trợ quyết định (Streamlit)
├── tests/                         # kiểm tra hàm chọn ngưỡng
├── 01_eda_3B.ipynb
├── 02_preprocessing.ipynb
├── 03_modeling.ipynb
├── 04_feature_engineering.ipynb
├── 05_evaluation.ipynb
├── 06_deployment_demo.ipynb
├── 07_reliability_monitoring.ipynb
├── secom_utils.py                 # nạp dữ liệu, chia train/test, pipeline tiền xử lý chung, chỉ số đánh giá
├── secom_preprocessing.py         # file của giảng viên (MissingRateSelector), không sửa
├── secom_cost_sensitive.py        # pipeline mô hình, chọn ngưỡng theo chi phí, nested CV (03)
├── secom_feature_engineering.py   # các bước feature engineering (04)
├── secom_decision.py              # nạp policy, risk score, khuyến nghị (05, 06, 07, dashboard)
├── requirements.txt
└── README.md
```

## Notebook → lifecycle → chương báo cáo

Chương báo cáo theo cấu trúc 8 chương trong "Yêu cầu Đồ án cuối kỳ".

| Notebook | Bước lifecycle | Bài lab của thầy | Chương báo cáo |
|---|---|---|---|
| `01_eda_3B.ipynb` | 1. Problem Definition, 2. Data Understanding | Lab 01 | Chương 1, Chương 2 |
| `02_preprocessing.ipynb` | 3. Data Preparation | Lab 02 | Chương 4 (Preprocessing) |
| `03_modeling.ipynb` | 4. Method Selection, 5. Model Development | Lab 03, Lab 06 | Chương 3 (Method selection), Chương 4 (Models, Training) |
| `04_feature_engineering.ipynb` | 3. Data Preparation (feature engineering, kiểm chứng trên mô hình đã chọn) | Nhóm bổ sung | Chương 4 (Feature engineering) |
| `05_evaluation.ipynb` | 6. Evaluation | Lab 03, Lab 06 | Chương 5 |
| `06_deployment_demo.ipynb` + `app/dashboard.py` | 7. Deployment | Phần mới theo đề | Chương 3 (System architecture), Chương 6 |
| `07_reliability_monitoring.ipynb` | 8. Monitoring and Improvement | Phần mới theo đề | Chương 7 |

## Thứ tự chạy

`01 → 02 → 03 → 04 → 05 → 06 → 07`, sau đó dashboard.

- 04 chạy sau 03 vì ablation feature engineering thử trên đúng cấu hình mô hình mà 03 đã chọn.
- 04, 05, 06, 07 và dashboard đọc policy `emc_r10 / cost_selected` trong `artifacts/cost_sensitive/` (do 03 lưu).
- 06 và 07 đọc thêm các bảng của 05 trong `artifacts/results/`.

Chạy dashboard từ thư mục gốc:

```bash
streamlit run app/dashboard.py
```

Chạy kiểm tra hàm chọn ngưỡng:

```bash
python -m unittest tests.test_cost_sensitive_threshold
```

## Tạo môi trường

Windows (PowerShell):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Linux / macOS:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Thành viên và phân công

<!-- TODO -->
