### I. BẢN CHẤT LÝ THUYẾT

Mô hình tuyến tính biểu diễn đầu ra dưới dạng:

\[
\hat{y}=w_0+w_1x_1+w_2x_2
\]

Để mô hình học được quan hệ phức tạp hơn, ta tạo thêm:

1. **Polynomial Features:** Thêm lũy thừa của biến, như \(x_1^2,x_1^3\), để mô hình hóa quan hệ cong.
2. **Interaction Terms:** Thêm tích giữa các biến, như \(x_1x_2\), để biểu diễn tác động của một biến phụ thuộc vào biến khác.

#### 1. Các thành phần được tạo ra

Với \(X=[x_1,x_2]\), bậc \(d=2\):

- **Bias:** \(1\)
- **Đặc trưng gốc:** \(x_1,x_2\)
- **Bình phương:** \(x_1^2,x_2^2\)
- **Tương tác:** \(x_1x_2\)

`interaction_only=True` loại bỏ các lũy thừa của cùng một biến, chỉ giữ tích của các biến khác nhau.

#### 2. Bùng nổ số lượng đặc trưng

Với \(n\) đặc trưng ban đầu và bậc tối đa \(d\), khi bao gồm bias, số đặc trưng đầu ra là:

\[
N_{\text{out}}=\binom{n+d}{d}=\frac{(n+d)!}{n!\,d!}
\]

- \(n=10,d=2\): \(N_{\text{out}}=66\).
- \(n=100,d=3\): \(N_{\text{out}}=176.851\).

Số lượng đặc trưng tăng nhanh khi \(n\) hoặc \(d\) tăng, làm tăng chi phí tính toán và nguy cơ quá khớp (*Overfitting*). Có thể kết hợp **Feature Selection** hoặc điều chuẩn như **Lasso (L1)** để giảm số đặc trưng không cần thiết.