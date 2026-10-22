# Imbalanced Learning — Oversampling

**Mục đích:** Xử lý dữ liệu mất cân bằng bằng cách tăng số lượng mẫu của lớp thiểu số, giúp mô hình có thêm dữ liệu để học lớp này.

## SMOTE (Synthetic Minority Over-sampling Technique)

- **Ý tưởng:** Thay vì sao chép các điểm dữ liệu cũ, tạo ra những mẫu thiểu số tổng hợp mới.
- **Cách làm:** Chọn một điểm thuộc lớp thiểu số, tìm \(k\) láng giềng gần nhất cũng thuộc lớp thiểu số, sau đó chọn một láng giềng và sinh một điểm mới ngẫu nhiên trên đoạn thẳng nối hai điểm.
- **Đặc điểm:** Tạo mẫu mới bằng nội suy giữa các điểm thiểu số, giúp tăng số lượng mẫu mà không đơn thuần lặp lại dữ liệu cũ.

## Borderline-SMOTE

- **Ý tưởng:** Tập trung sinh mẫu tại những vùng mà lớp thiểu số có nguy cơ bị phân loại sai.
- **Cách làm:** Xác định các mẫu thiểu số gần ranh giới giữa các lớp dựa trên thành phần lớp của những láng giềng lân cận, sau đó ưu tiên sinh mẫu từ các điểm này.
- **Đặc điểm:** Tập trung bổ sung dữ liệu ở vùng ranh giới thay vì phân bố việc sinh mẫu đồng đều trên toàn bộ lớp thiểu số.

## ADASYN (Adaptive Synthetic Sampling)

- **Ý tưởng:** Phân bổ số lượng mẫu tổng hợp tùy theo mức độ khó học của từng mẫu thiểu số.
- **Cách làm:** Các mẫu thiểu số có nhiều láng giềng thuộc lớp đa số thường được xem là khó học và được phân bổ nhiều mẫu tổng hợp hơn. Các mẫu dễ phân biệt hơn được phân bổ ít mẫu hơn.
- **Đặc điểm:** Tập trung tăng cường dữ liệu tại những vùng khó phân loại, giúp mô hình chú ý hơn đến các mẫu thiểu số này.
- **Lưu ý:** Việc sinh quá nhiều mẫu tại vùng chồng lấn hoặc nhiễu có thể làm giảm chất lượng mô hình.