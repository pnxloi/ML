#### 1. Tại sao cần rời rạc hóa?

- **Mô hình hóa quan hệ phi tuyến:** Chia biến liên tục thành các thùng và mã hóa One-Hot giúp Linear/Logistic Regression học hệ số riêng cho từng thùng, tạo hàm bậc thang (*Piecewise Constant*).
- **Giảm ảnh hưởng của ngoại lai:** Các giá trị trong cùng thùng được biểu diễn chung một nhóm, hạn chế ảnh hưởng của độ lớn cực trị.
- **Tăng khả năng diễn giải:** Chia *Tuổi* thành các nhóm giúp kết quả dễ hiểu và thuận tiện xây dựng quy tắc nghiệp vụ.

#### 2. Ba chiến lược phân chia thùng (Binning Strategies)

Giả sử chia dữ liệu thành \(k\) thùng:

| **Chiến lược** | **Cách xác định biên thùng** | **Đặc tính** |
|---|---|---|
| **Uniform (Equal-width)** | Chia đều \([x_{\min},x_{\max}]\), độ rộng mỗi thùng \(W=\frac{x_{\max}-x_{\min}}{k}\). | Đơn giản nhưng nhạy với ngoại lai; dữ liệu có thể tập trung vào một vài thùng. |
| **Quantile (Equal-frequency)** | Dùng các phân vị để mỗi thùng chứa số mẫu xấp xỉ bằng nhau. | Phân bố mẫu tương đối đều; giá trị trùng nhau có thể khiến số mẫu giữa các thùng chênh lệch. |
| **K-Means** | Tìm \(k\) tâm cụm, sắp xếp chúng rồi đặt biên tại trung điểm hai tâm liên tiếp: \(b_i=\frac{c_i+c_{i+1}}{2}\). | Phản ánh cấu trúc cụm dữ liệu; độ rộng thùng không đều và nhạy với ngoại lai. |

**Lưu ý:** Xác định biên thùng trên tập huấn luyện rồi áp dụng cho validation/test để tránh *Data Leakage*.