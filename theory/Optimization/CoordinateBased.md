# Coordinate Descent, Lasso và Elastic Net

## I. NGUYÊN LÝ TỔNG QUÁT CỦA COORDINATE DESCENT (CD)

Khác với Gradient Descent cập nhật đồng thời toàn bộ vector tham số \(w \in \mathbb{R}^d\) theo một vector hướng, Coordinate Descent tối ưu hóa bằng cách chia bài toán \(d\) chiều thành \(d\) bài toán tối ưu một chiều lặp đi lặp lại.

### 1. Đặt bài toán

Xét bài toán tìm cực tiểu của hàm mục tiêu \(F(w)\):

$$
\min_{w \in \mathbb{R}^d} F(w_1,w_2,\ldots,w_d)
$$

### 2. Cơ chế cập nhật luân phiên (Exact Coordinate Minimization)

Tại mỗi bước lặp \(t\), thuật toán cố định \(d-1\) tọa độ và chỉ cực tiểu hóa chính xác theo một tọa độ \(w_j\):

$$
w_j^{(t+1)}
=
\arg\min_{z \in \mathbb{R}}
F\left(
w_1^{(t+1)},\ldots,w_{j-1}^{(t+1)},z,
w_{j+1}^{(t)},\ldots,w_d^{(t)}
\right)
$$

Lặp lại quy trình tuần tự qua các tọa độ \(j=1,2,\ldots,d\) (Cyclic Coordinate Descent) cho đến khi đạt điều kiện hội tụ.

### 3. Điều kiện hội tụ (Định lý Tseng, 1993)

- **Trường hợp hàm trơn (Smooth function):** Với hàm lồi, khả vi liên tục và các giả thiết thích hợp, Coordinate Descent có thể hội tụ về giá trị cực tiểu toàn cục.
- **Hạn chế với hàm không trơn tổng quát:** Nếu \(F(w)\) không khả vi tại một số điểm, CD có thể dừng tại điểm mà không tọa độ đơn lẻ nào làm giảm hàm, dù vẫn có thể tồn tại hướng kết hợp nhiều tọa độ làm giảm hàm.
- **Điều kiện hội tụ với cấu trúc tách rời (Separable Structure):** Xét hàm mục tiêu có dạng:

$$
F(w)=g(w)+\sum_{j=1}^{d}h_j(w_j)
$$

Trong đó \(g(w)\) là hàm lồi, khả vi và mỗi \(h_j(w_j)\) là hàm lồi một biến, có thể không khả vi. Với các giả thiết hội tụ thích hợp, Coordinate Descent hội tụ về nghiệm tối ưu. Cả Lasso, với \(h_j(w_j)=\lambda |w_j|\), và Elastic Net đều có cấu trúc này.

## II. BÀI TOÁN HỒI QUY TUYẾN TÍNH THUẦN (OLS) DƯỚI GÓC NHÌN COORDINATE DESCENT

Để tạo bước đệm, ta xét bài toán bình phương tối thiểu (Ordinary Least Squares - OLS) trước khi thêm các số hạng phạt regularizer.

### 1. Thiết lập ma trận và hàm mục tiêu

- **Ma trận dữ liệu:**

$$
X=[x^{(1)},x^{(2)},\ldots,x^{(d)}]\in\mathbb{R}^{N\times d}
$$

Trong đó \(x^{(j)}\in\mathbb{R}^{N\times 1}\) là cột đặc trưng thứ \(j\).

- **Vector nhãn thực tế:**

$$
y\in\mathbb{R}^{N\times 1}
$$

- **Vector trọng số:**

$$
w=[w_1,w_2,\ldots,w_d]^T\in\mathbb{R}^{d\times 1}
$$

Giả sử dữ liệu đã được center để triệt tiêu bias \(b\).

Hàm mất mát bình phương:

$$
\begin{aligned}
J(w)
&=\frac{1}{2N}\|y-Xw\|_2^2\\
&=\frac{1}{2N}\left\|y-\sum_{k=1}^{d}x^{(k)}w_k\right\|_2^2
\end{aligned}
$$

### 2. Tách biến tọa độ thứ \(j\) (Isolating the \(j\)-th Coordinate)

Tách riêng đóng góp của đặc trưng thứ \(j\):

$$
Xw=\sum_{k\ne j}x^{(k)}w_k+x^{(j)}w_j
$$

Khi cố định mọi \(w_k\) với \(k\ne j\), phần dự đoán từ các đặc trưng còn lại được gọi là **phần dư từng phần (Partial Residual)**:

$$
r^{(-j)}=y-\sum_{k\ne j}x^{(k)}w_k
\in\mathbb{R}^{N\times 1}
$$

Ý nghĩa: \(r^{(-j)}\) là phần của nhãn mục tiêu \(y\) chưa được giải thích bởi các biến khác ngoài \(x^{(j)}\).

Khi đó:

$$
y-Xw=r^{(-j)}-x^{(j)}w_j
$$

Hàm mục tiêu theo riêng biến \(w_j\):

$$
\begin{aligned}
f(w_j)
&=\frac{1}{2N}\|r^{(-j)}-x^{(j)}w_j\|_2^2\\
&=\frac{1}{2N}\left[
(r^{(-j)})^T r^{(-j)}
-2w_j(x^{(j)})^T r^{(-j)}
+w_j^2(x^{(j)})^T x^{(j)}
\right]
\end{aligned}
$$

### 3. Đạo hàm và nghiệm giải tích

Lấy đạo hàm riêng theo biến vô hướng \(w_j\):

$$
\frac{df(w_j)}{dw_j}
=
\frac{1}{N}
\left[
-(x^{(j)})^T r^{(-j)}
+w_j(x^{(j)})^T x^{(j)}
\right]
$$

Cho đạo hàm bằng \(0\):

$$
\begin{aligned}
\frac{df(w_j)}{dw_j}=0
&\iff w_j(x^{(j)})^T x^{(j)}
=(x^{(j)})^T r^{(-j)}\\
\implies w_j^*
&=\frac{(x^{(j)})^T r^{(-j)}}{\|x^{(j)}\|_2^2}\\
&=\frac{\sum_{i=1}^{N}x_{ij}r_i^{(-j)}}{\sum_{i=1}^{N}x_{ij}^2}
\end{aligned}
$$

Nếu dữ liệu được chuẩn hóa sao cho mỗi cột có \(\|x^{(j)}\|_2^2=N\), công thức rút gọn thành:

$$
w_j^*=\frac{1}{N}(x^{(j)})^T r^{(-j)}
$$

## III. TỐI ƯU HÓA LASSO REGRESSION BẰNG COORDINATE DESCENT

Hồi quy Lasso (Least Absolute Shrinkage and Selection Operator) bổ sung số hạng phạt chuẩn \(L_1\) để tạo tính thưa (Sparsity), tức có thể triệt tiêu trọng số về chính xác \(0\).

### 1. Hàm mục tiêu của Lasso

$$
\begin{aligned}
F(w)
&=\frac{1}{2N}\|y-Xw\|_2^2+\lambda\|w\|_1\\
&=\frac{1}{2N}\|y-Xw\|_2^2+\lambda\sum_{j=1}^{d}|w_j|,
\quad \lambda>0
\end{aligned}
$$

Hàm số không khả vi tại \(w_j=0\) do đạo hàm của hàm trị tuyệt đối không tồn tại tại gốc. Vì vậy, cần dùng khái niệm **vi phân dưới (Subdifferential)** thay vì chỉ dùng đạo hàm thông thường.

### 2. Công cụ toán học: Vi phân dưới (Subgradient & Subdifferential)

**Định nghĩa:** Cho hàm lồi \(h:\mathbb{R}\to\mathbb{R}\). Một số thực \(v\) được gọi là một đạo hàm dưới (Subgradient) của \(h\) tại \(x_0\) nếu:

$$
h(x)\ge h(x_0)+v(x-x_0),
\quad \forall x\in\mathbb{R}
$$

Tập hợp tất cả các đạo hàm dưới tại \(x_0\) được gọi là vi phân dưới (Subdifferential), ký hiệu \(\partial h(x_0)\).

Áp dụng cho hàm trị tuyệt đối \(h(w)=|w|\):

$$
\partial |w|=
\begin{cases}
\{+1\}, & w>0,\\
[-1,1], & w=0,\\
\{-1\}, & w<0.
\end{cases}
$$

**Điều kiện tối ưu Fermat suy rộng:** Điểm \(w^*\) là cực tiểu toàn cục của hàm lồi \(F(w)\) khi và chỉ khi:

$$
0\in\partial F(w^*)
$$

### 3. Chứng minh từng bước: Nghiệm đóng qua toán tử ngưỡng mềm (Soft-Thresholding)

Tách riêng biến \(w_j\) trong bài toán Lasso:

$$
f(w_j)=
\frac{1}{2N}\|r^{(-j)}-x^{(j)}w_j\|_2^2
+\lambda|w_j|+\text{const}
$$

**Giả thiết chuẩn hóa:** Giả sử các cột đặc trưng được chuẩn hóa sao cho:

$$
\frac{1}{N}\|x^{(j)}\|_2^2
=\frac{1}{N}(x^{(j)})^T x^{(j)}=1
$$

Khai triển phần bình phương sai số theo \(w_j\):

$$
f(w_j)=\frac{1}{2}w_j^2-\rho_jw_j
+\lambda|w_j|+\text{const}
$$

Trong đó:

$$
\rho_j=\frac{1}{N}(x^{(j)})^T r^{(-j)}
$$

là đại lượng biểu thị mức độ tương quan giữa đặc trưng \(x^{(j)}\) với phần dư.

Bỏ hằng số không phụ thuộc vào \(w_j\), hàm mục tiêu rút gọn là:

$$
f(w_j)=\frac{1}{2}w_j^2-\rho_jw_j+\lambda|w_j|
$$

Lấy vi phân dưới theo \(w_j\):

$$
\partial f(w_j)=w_j-\rho_j+\lambda\partial|w_j|
$$

Để tìm điểm cực tiểu \(w_j^*\), giải điều kiện \(0\in\partial f(w_j^*)\), tương đương:

$$
\rho_j-w_j^*\in\lambda\partial|w_j^*|
$$

Biện luận qua ba trường hợp.

**Trường hợp 1: \(w_j^*>0\)**

Khi đó \(\partial|w_j^*|=\{1\}\). Phương trình trở thành:

$$
\rho_j-w_j^*=\lambda
\implies w_j^*=\rho_j-\lambda
$$

Điều kiện nhất quán để \(w_j^*>0\):

$$
\rho_j-\lambda>0
\iff \rho_j>\lambda
$$

**Trường hợp 2: \(w_j^*<0\)**

Khi đó \(\partial|w_j^*|=\{-1\}\). Phương trình trở thành:

$$
\rho_j-w_j^*=-\lambda
\implies w_j^*=\rho_j+\lambda
$$

Điều kiện nhất quán để \(w_j^*<0\):

$$
\rho_j+\lambda<0
\iff \rho_j<-\lambda
$$

**Trường hợp 3: \(w_j^*=0\)**

Khi đó \(\partial|w_j^*|=[-1,1]\). Phương trình trở thành:

$$
\rho_j\in\lambda[-1,1]
\iff |\rho_j|\le\lambda
$$

### 4. Kết quả chứng minh: Toán tử ngưỡng mềm (Soft-Thresholding Operator)

Hợp nhất cả ba trường hợp, ta thu được nghiệm giải tích duy nhất:

$$
w_j^*=
\begin{cases}
\rho_j-\lambda, & \rho_j>\lambda,\\
0, & |\rho_j|\le\lambda,\\
\rho_j+\lambda, & \rho_j<-\lambda.
\end{cases}
$$

Biểu diễn gọn qua toán tử ngưỡng mềm \(S_\lambda(z)\):

$$
S_\lambda(z)=\operatorname{sign}(z)\max(0,|z|-\lambda)
$$

**Quy tắc cập nhật Lasso bằng Coordinate Descent — trường hợp tổng quát chưa chuẩn hóa**

Đặt:

$$
z_j=\frac{1}{N}\|x^{(j)}\|_2^2
$$

Khi đó:

$$
w_j\leftarrow\frac{S_\lambda(\rho_j)}{z_j}
$$

với:

$$
\rho_j=\frac{1}{N}(x^{(j)})^T
\left(y-Xw+x^{(j)}w_j\right)
$$

**Bản chất cơ chế thưa hóa (Sparsity):** Khi mức tương quan giữa đặc trưng thứ \(j\) với phần dư \(\rho_j\) không đủ lớn để vượt ngưỡng phạt \(\lambda\), tức \(|\rho_j|\le\lambda\), trọng số \(w_j\) bị gán bằng \(0\). Đây là lý do Lasso có khả năng tự động chọn lọc đặc trưng (Feature Selection).

## IV. TỐI ƯU HÓA ELASTIC NET BẰNG COORDINATE DESCENT

Elastic Net (Zou & Hastie, 2005) được thiết kế để khắc phục một số hạn chế của Lasso:

- Khi số đặc trưng \(d>N\), nghiệm Lasso có thể chọn không quá \(N\) đặc trưng khác không trong các điều kiện thông thường.
- Khi có một nhóm đặc trưng tương quan rất cao (Collinear Features), Lasso có xu hướng chọn một biến và loại bỏ các biến còn lại; Elastic Net có thể khuyến khích chọn nhóm biến tương quan cùng nhau.

Elastic Net kết hợp số hạng phạt chuẩn \(L_1\) và \(L_2^2\).

### 1. Hàm mục tiêu của Elastic Net

Dùng hai hệ số phạt độc lập \(\lambda_1,\lambda_2\ge0\):

$$
F(w)=
\frac{1}{2N}\|y-Xw\|_2^2
+\lambda_1\|w\|_1
+\frac{\lambda_2}{2}\|w\|_2^2
$$

Hoặc viết dưới dạng tham số hóa kết hợp \((\alpha,\lambda)\), với \(\alpha\in[0,1]\):

$$
F(w)=
\frac{1}{2N}\|y-Xw\|_2^2
+\lambda\left(
\alpha\sum_{j=1}^{d}|w_j|
+\frac{1-\alpha}{2}\sum_{j=1}^{d}w_j^2
\right)
$$

Để chứng minh quy tắc cập nhật tổng quát, sử dụng hai hệ số phạt độc lập \(\lambda_1\) và \(\lambda_2\).

### 2. Chứng minh từng bước quy tắc cập nhật

Tách riêng biến \(w_j\) và cố định toàn bộ tọa độ \(k\ne j\):

$$
f(w_j)=
\frac{1}{2N}\|r^{(-j)}-x^{(j)}w_j\|_2^2
+\lambda_1|w_j|
+\frac{\lambda_2}{2}w_j^2+\text{const}
$$

Đặt:

$$
z_j=\frac{1}{N}\|x^{(j)}\|_2^2
=\frac{1}{N}(x^{(j)})^T x^{(j)}
$$

và:

$$
\rho_j=\frac{1}{N}(x^{(j)})^T r^{(-j)}
$$

Khai triển số hạng sai số bình phương theo \(w_j\):

$$
f(w_j)=
\frac{1}{2}z_jw_j^2-\rho_jw_j
+\frac{\lambda_2}{2}w_j^2+\lambda_1|w_j|+\text{const}
$$

Gộp các số hạng bậc hai:

$$
f(w_j)=
\frac{1}{2}(z_j+\lambda_2)w_j^2
-\rho_jw_j+\lambda_1|w_j|+\text{const}
$$

Lấy vi phân dưới theo \(w_j\):

$$
\partial f(w_j)=
(z_j+\lambda_2)w_j-\rho_j
+\lambda_1\partial|w_j|
$$

Điều kiện tối ưu Fermat suy rộng:

$$
0\in\partial f(w_j^*)
\iff
\rho_j-(z_j+\lambda_2)w_j^*
\in\lambda_1\partial|w_j^*|
$$

Biện luận ba trường hợp.

**Trường hợp 1: \(w_j^*>0\)**

Khi đó \(\partial|w_j^*|=\{1\}\):

$$
\begin{aligned}
\rho_j-(z_j+\lambda_2)w_j^*&=\lambda_1\\
(z_j+\lambda_2)w_j^*&=\rho_j-\lambda_1\\
w_j^*&=\frac{\rho_j-\lambda_1}{z_j+\lambda_2}
\end{aligned}
$$

Điều kiện \(w_j^*>0\) là \(\rho_j>\lambda_1\), giả sử \(z_j+\lambda_2>0\).

**Trường hợp 2: \(w_j^*<0\)**

Khi đó \(\partial|w_j^*|=\{-1\}\):

$$
\begin{aligned}
\rho_j-(z_j+\lambda_2)w_j^*&=-\lambda_1\\
(z_j+\lambda_2)w_j^*&=\rho_j+\lambda_1\\
w_j^*&=\frac{\rho_j+\lambda_1}{z_j+\lambda_2}
\end{aligned}
$$

Điều kiện \(w_j^*<0\) là \(\rho_j<-\lambda_1\).

**Trường hợp 3: \(w_j^*=0\)**

Khi đó \(\partial|w_j^*|=[-1,1]\):

$$
\rho_j\in\lambda_1[-1,1]
\iff |\rho_j|\le\lambda_1
$$

### 3. Kết quả chứng minh: Quy tắc cập nhật khép kín của Elastic Net

Hợp nhất các kết quả qua toán tử Soft-Thresholding:

$$
w_j^*=\frac{S_{\lambda_1}(\rho_j)}{z_j+\lambda_2}
$$

Viết tường minh:

$$
w_j\leftarrow
\frac{\operatorname{sign}(\rho_j)\max(0,|\rho_j|-\lambda_1)}
{\frac{1}{N}\|x^{(j)}\|_2^2+\lambda_2}
$$

với:

$$
\rho_j=\frac{1}{N}(x^{(j)})^T
\left(y-Xw+x^{(j)}w_j\right)
$$

**So sánh bản chất hình học:**

- Tử số \(S_{\lambda_1}(\rho_j)\) chịu trách nhiệm chọn lọc biến và triệt tiêu trọng số về \(0\), là tính chất của \(L_1\).
- Mẫu số có thêm \(\lambda_2>0\), chịu trách nhiệm co rút đều trọng số (Shrinkage) và tăng ổn định khi các biến cộng tuyến mạnh, là tính chất của \(L_2\) (Ridge).

## V. TỔNG HỢP SO SÁNH CÁC HỌ THUẬT TOÁN TỐI ƯU (MODULE III)

| Phương pháp | Loại thông tin sử dụng | Cách thức dịch chuyển | Ưu điểm cốt lõi | Nhược điểm / Rào cản |
|---|---|---|---|---|
| Batch Gradient Descent (BGD) | Gradient bậc 1 \(\nabla J\) | Cập nhật đồng thời mọi chiều ngược hướng \(\nabla J\) | Dễ cài đặt, tổng quát cho các hàm khả vi | Tốn kém khi \(N\) lớn; nhạy cảm với learning rate \(\eta\) |
| Momentum / Adam / AdamW | Gradient bậc 1 + ước lượng moment \((\beta_1,\beta_2)\) | Cập nhật đồng thời, kết hợp quán tính và thích ứng theo từng tọa độ | Có thể tăng tốc trong các hướng phù hợp; learning rate được điều chỉnh thích ứng | Siêu tham số phức tạp; quỹ đạo có thể dao động |
| Newton–Raphson / L-BFGS | Gradient bậc 1 + thông tin độ cong bậc 2 (Hessian \(H\) hoặc xấp xỉ) | Cập nhật theo hướng liên quan đến \(-H^{-1}\nabla J\) hoặc xấp xỉ hướng Newton | Có thể hội tụ rất nhanh gần cực tiểu; phương pháp Newton không cần dò learning rate theo cách GD thông thường | Chi phí tính toán/bộ nhớ cao với Newton đầy đủ; L-BFGS giảm bộ nhớ nhưng vẫn có thể tốn kém trên dữ liệu lớn |
| Coordinate Descent (CD) | Cực tiểu hóa một chiều (giải tích hoặc Subgradient) | Cập nhật luân phiên từng tọa độ, cố định các tọa độ còn lại | Có nghiệm đóng cho từng tọa độ trong OLS/Lasso/Elastic Net; xử lý tốt số hạng không trơn như Lasso | Khó tận dụng song song toàn ma trận trên GPU trong dạng cyclic; có thể gặp vấn đề với hàm không trơn không có cấu trúc phù hợp |