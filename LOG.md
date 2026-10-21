# Learning & Development Log

Nhật ký ghi lại tiến độ học tập, các bước dẫn xuất toán học, những vấn đề lý thuyết cần lưu ý, lỗi kỹ thuật và hướng giải quyết.

---

## [2026-10-21] - Thiết lập môi trường và dẫn xuất OLS

### 1. Nội dung đã thực hiện

- Hoàn thành cấu trúc repository và thiết lập môi trường ảo `.venv` độc lập cho dự án.
- Dẫn xuất nghiệm giải tích của phương pháp Ordinary Least Squares (OLS) thông qua đạo hàm ma trận.

Hàm mất mát:

$$
J(\mathbf{w}) = \frac{1}{2}\|\mathbf{X}\mathbf{w}-\mathbf{y}\|_2^2
$$

Khai triển hàm mất mát:

$$
J(\mathbf{w}) = \frac{1}{2}(\mathbf{X}\mathbf{w}-\mathbf{y})^T(\mathbf{X}\mathbf{w}-\mathbf{y})
$$

Tính gradient và giải phương trình đạo hàm bằng không:

$$
\nabla_{\mathbf{w}}J(\mathbf{w})
= \mathbf{X}^T(\mathbf{X}\mathbf{w}-\mathbf{y}) = \mathbf{0}
$$

Suy ra phương trình chuẩn (*Normal Equation*):

$$
\mathbf{X}^T\mathbf{X}\mathbf{w}=\mathbf{X}^T\mathbf{y}
$$

Nếu \(\mathbf{X}^T\mathbf{X}\) khả nghịch, nghiệm tối ưu là:

$$
\mathbf{w}^*=(\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}
$$

### 2. Vấn đề học thuật và điểm cần lưu ý

- **Điều kiện khả nghịch:** Ma trận \(\mathbf{X}^T\mathbf{X}\) khả nghịch khi các cột của \(\mathbf{X}\) độc lập tuyến tính, tức là \(\operatorname{rank}(\mathbf{X})=d\), với \(d\) là số cột của ma trận thiết kế.
- **Trường hợp số đặc trưng lớn hơn số mẫu:** Khi \(d>n\), với \(n\) là số mẫu, các cột của \(\mathbf{X}\) không thể độc lập tuyến tính. Do đó, \(\mathbf{X}^T\mathbf{X}\) không khả nghịch.
- **Đa cộng tuyến:** Khi các đặc trưng phụ thuộc tuyến tính, ma trận \(\mathbf{X}^T\mathbf{X}\) suy biến. Nếu các đặc trưng gần phụ thuộc tuyến tính, ma trận có thể bị điều kiện kém, khiến nghiệm nhạy cảm với sai số số học.
- **Ridge Regression:** Phương pháp này thêm thành phần điều chuẩn vào hàm mất mát, giúp cải thiện tính ổn định của nghiệm. Với \(\lambda>0\), nghiệm có dạng:

$$
\mathbf{w}^*_{\text{ridge}}
= (\mathbf{X}^T\mathbf{X}+\lambda\mathbf{I})^{-1}
\mathbf{X}^T\mathbf{y}
$$

Công thức trên giả định điều chuẩn được áp dụng cho toàn bộ vector hệ số. Nếu không điều chuẩn hệ số chặn, cần điều chỉnh ma trận điều chuẩn tương ứng.

### 3. Việc cần làm tiếp theo

- [ ] Cài đặt class `LinearRegression` thuần `NumPy`, hỗ trợ hai phương pháp: nghiệm giải tích (*Normal Equation*) và tối ưu xấp xỉ bằng *Gradient Descent*.
- [ ] Kiểm thử kết quả cài đặt bằng cách đối chiếu với `scikit-learn`.
- [ ] Nghiên cứu và chứng minh tốc độ hội tụ \(O(1/k)\) của Gradient Descent đối với hàm lồi và khả vi có gradient \(L\)-Lipschitz, dưới các giả thiết phù hợp.

---

## [YYYY-MM-DD] - Tiêu đề chủ đề học

### 1. Nội dung đã thực hiện

- Ghi lại các khái niệm, thuật toán hoặc nội dung đã nghiên cứu.
- Ghi lại các công thức quan trọng cùng những bước dẫn xuất hoặc chứng minh đã hoàn thành.
- Ghi lại các phần cài đặt, thử nghiệm và kết quả đạt được.

### 2. Vấn đề học thuật và điểm cần lưu ý

- Ghi lại những giả thiết cần thiết để áp dụng công thức hoặc thuật toán.
- Nêu các điểm chưa hiểu rõ, các lỗi kỹ thuật hoặc những hạn chế phát hiện được.
- Ghi lại cách giải quyết hoặc hướng nghiên cứu tiếp theo.

### 3. Việc cần làm tiếp theo

- [ ] Công việc cần thực hiện thứ nhất.
- [ ] Công việc cần thực hiện thứ hai.
- [ ] Công việc cần thực hiện thứ ba.