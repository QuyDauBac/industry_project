# SECOM – Context dataset (thông tin do tác giả xác nhận)

> Chỉ ghi những gì **chính tác giả** (Michael McCann, Adrian Johnston) nêu trong `secom.names` và trang UCI (nội dung trang là mô tả của người donate). Các số liệu EDA tự đo **không** nằm trong file này.
> Ngày tra cứu: 2026-11-25.

## 1. Nguồn

| Mục | Giá trị |
|---|---|
| Tên | SECOM |
| Trang UCI | https://archive.ics.uci.edu/dataset/179/secom |
| Tác giả / người donate | Michael McCann, Adrian Johnston |
| DOI | 10.24432/C54305 |
| License | CC BY 4.0 |
| Trích dẫn (APA, do UCI đề xuất) | McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 |
| File gốc | `secom.data`, `secom_labels.data`, `secom.names` (đóng gói trong `secom.zip`) |

## 2. Thông tin chung tác giả nêu

- Mô tả ngắn: dữ liệu từ một quy trình sản xuất bán dẫn.
- Loại dữ liệu: đa biến (Multivariate), feature kiểu số thực (Real).
- Số mẫu: **1567**.
- Số feature tác giả ghi: **591** (ma trận 1567 × 591). Xem mục 6, điểm lệch với file thật.
- Có giá trị thiếu: **Có**.
- Nhiệm vụ liên quan: **Classification**, **Causal-Discovery**.
- Số mẫu fail: **104**.

## 3. Bối cảnh và mục đích (theo tác giả)

- Quy trình sản xuất bán dẫn hiện đại được giám sát liên tục qua tín hiệu từ cảm biến và các điểm đo.
- Các tín hiệu chứa lẫn thông tin hữu ích, thông tin không liên quan và nhiễu. Kỹ sư thường có nhiều tín hiệu hơn mức cần thiết.
- Mỗi loại tín hiệu được coi là một feature, nên có thể dùng feature selection để chọn các tín hiệu liên quan nhất.
- Mục tiêu nghiệp vụ: giúp kỹ sư quy trình xác định các yếu tố ảnh hưởng đến yield excursion ở các công đoạn phía sau. Từ đó tăng thông lượng, rút ngắn thời gian học quy trình và giảm chi phí trên mỗi đơn vị.
- Mục tiêu kỹ thuật: xếp hạng feature theo tác động lên yield tổng thể của sản phẩm. Có thể xét thêm quan hệ nhân quả để xác định các feature chính.

## 4. Một mẫu là gì (theo tác giả)

- Mỗi mẫu đại diện cho **một "production entity"** (một đơn vị sản xuất) cùng các feature đo được của nó.
- Nhãn là kết quả pass/fail của **bài kiểm tra tại line nội bộ** (in-house line testing).
- Timestamp là thời điểm của chính lần test đó.
- Tác giả **không nói** đơn vị đó cụ thể là wafer, die, lô hay thiết bị hoàn chỉnh. Tác giả cũng không nói feature được đo ở công đoạn nào. Trong báo cáo nên dùng đúng thuật ngữ "đơn vị sản xuất (production entity)".

## 5. Cấu trúc dữ liệu (theo tác giả)

- Gồm **2 file**: file dữ liệu SECOM (1567 × 591) và file nhãn chứa phân loại kèm timestamp.
- Định dạng text thô, mỗi dòng là một mẫu, các feature cách nhau bằng khoảng trắng.
- Giá trị thiếu biểu diễn bằng `NaN` (theo kiểu MATLAB). Mức độ thiếu khác nhau tùy từng feature.
- Tác giả lưu ý cần xử lý giá trị thiếu, hoặc ở bước tiền xử lý, hoặc ngay trong kỹ thuật được áp dụng.
- Quy ước nhãn (theo trang UCI): `-1` = pass, `1` = fail.
- Tác giả **không cung cấp** tên feature, đơn vị đo hay ý nghĩa vật lý của từng cột.

## 6. Điểm lệch cần nhớ khi trích dẫn

| Nội dung | Lời tác giả / trang UCI | Thực tế |
|---|---|---|
| Số feature | `.names` và UCI đều ghi 591 | `secom.data` có **590 cột** (đã đếm trực tiếp, mọi dòng đều 590 giá trị). Tác giả không giải thích chênh lệch |
| Quy ước nhãn | `.names` viết ".1 là pass, 1 là fail" (lỗi đánh máy). UCI ghi `-1` là pass, `1` là fail | Dữ liệu dùng `-1` / `1`, và có đúng 104 nhãn `1` khớp số fail tác giả nêu |
| Ngày donate | `.names`: 2008-11-19. UCI: 2008-11-18 | Hai nguồn khác nhau 1 ngày |
| Lĩnh vực | `.names`: Computer. UCI: Computer Science | Khác cách ghi |
| Dòng S2N trong bảng baseline | `.names` ghi `73.1 +2.1` | Thiếu dấu ±, lỗi chính tả |

## 7. Cách đánh giá tác giả khuyến nghị

- Gửi kết quả theo hướng độ liên quan của feature đối với khả năng dự đoán, dùng **tỷ lệ lỗi** làm thước đo.
- Nên dùng **cross-validation** để tạo kết quả.

## 8. Baseline của tác giả

Thiết lập:

- Tiền xử lý: chuẩn hóa dữ liệu và loại bỏ feature hằng số.
- Feature selection: chọn **40 feature** xếp hạng cao nhất.
- Bộ phân loại: kernel ridge đơn giản.
- Đánh giá: **10-fold cross-validation**, thước đo là **BER** (balanced error rate).
- Dữ liệu: 1567 mẫu, 591 feature (theo tác giả), 104 mẫu fail.

Kết quả (đơn vị %, trung bình ± độ lệch chuẩn):

| Phương pháp (40 feature) | BER | True + | True − |
|---|---|---|---|
| S2N (signal to noise) | 34.5 ± 2.6 | 57.8 ± 5.3 | 73.1 ± 2.1 |
| T-test | 33.7 ± 2.1 | 59.6 ± 4.7 | 73.0 ± 1.8 |
| Relief | 40.1 ± 2.8 | 48.3 ± 5.9 | 71.6 ± 3.2 |
| Pearson | 34.1 ± 2.0 | 57.4 ± 4.3 | 74.4 ± 4.9 |
| F-test | 33.5 ± 2.2 | 59.1 ± 4.8 | 73.8 ± 1.8 |
| Gram Schmidt | 35.6 ± 2.4 | 51.2 ± 11.8 | 77.5 ± 2.3 |

Ghi chú: các con số trên là kết quả do tác giả công bố, chưa được chạy lại. Tác giả không giải thích "True +" và "True −" trong file, nên cách diễn giải hai cột này cần tự kiểm tra trước khi dùng.

## 9. Những gì tác giả KHÔNG nêu

- Tên, đơn vị và ý nghĩa của từng feature, loại cảm biến, công đoạn đo.
- "Production entity" cụ thể là gì.
- Tỷ lệ giá trị thiếu theo từng feature, số lượng feature hằng số.
- Khoảng thời gian thu thập dữ liệu, cách phân bố nhãn theo thời gian.
- Dữ liệu chi phí (cost) của lỗi hay của cảnh báo sai.
- Hình 2 mà `.names` nhắc đến (không có trong file).
