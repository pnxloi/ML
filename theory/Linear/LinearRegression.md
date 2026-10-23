
# Linear Regression — Giải phẫu toán học

Hồi quy tuyến tính (Linear Regression) là bài toán tìm một siêu phẳng (hyperplane) khớp nhất với tập dữ liệu sao cho tổng bình phương sai số giữa giá trị dự đoán và giá trị thực tế là nhỏ nhất. Dưới đây là toàn bộ giải phẫu toán học từ nguồn gốc công thức, kích thước ma trận qua từng phép biến đổi, cơ chế học (theo cả 2 phương pháp: Đạo hàm/Gradient Descent và Nghiệm đóng/Normal Equation) cùng code thực thi chi tiết.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

Giả sử chúng ta có một tập dữ liệu gồm \(N\) mẫu (samples), mỗi mẫu có \(d\) đặc trưng (features), và cần dự đoán \(1\) giá trị thực (target).

Để biểu diễn dưới dạng ma trận tổng quát (Vectorization) giúp tính toán song song toàn bộ \(N\) mẫu cùng lúc, các thành phần được định nghĩa như sau:

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| \(X\) | Ma trận đầu vào (Feature Matrix) | \((N\times d)\) | Gồm \(N\) hàng (mỗi hàng là 1 mẫu dữ liệu \(x^{(i)}\)) và \(d\) cột (mỗi cột là 1 đặc trưng). |
| \(Y\) | Vector nhãn thực tế (Ground Truth) | \((N\times1)\) | Cột chứa \(N\) giá trị thực tế tương ứng với \(N\) mẫu. |
| \(W\) | Ma trận trọng số (Weights) | \((d\times1)\) | Chứa \(d\) hệ số góc tương ứng với \(d\) đặc trưng. |
| \(b\) | Hệ số chệch (Bias / Intercept) | \((1\times1)\) (Scalar) | Một số thực duy nhất làm nhiệm vụ dịch chuyển siêu phẳng. |
| \(\hat{Y}\) | Vector dự đoán (Predictions) | \((N\times1)\) | Đầu ra của mô hình cho cả \(N\) mẫu. |

### Chi tiết hình thái của từng ma trận

$$
X
\=
\begin{bmatrix}
x_{11} & x_{12} & \cdots & x_{1d} \\
x_{21} & x_{22} & \cdots & x_{2d} \\
\vdots & \vdots & \ddots & \vdots \\
x_{N1} & x_{N2} & \cdots & x_{Nd}
\end{bmatrix}
\in \mathbb{R}^{N\times d}
$$

$$
W
\=
\begin{bmatrix}
w_1 \\
w_2 \\
\vdots \\
w_d
\end{bmatrix}
\in \mathbb{R}^{d\times1}
$$

$$
Y
\=
\begin{bmatrix}
y_1 \\
y_2 \\
\vdots \\
y_N
\end{bmatrix}
\in \mathbb{R}^{N\times1}
$$

$$
b\in\mathbb{R}
$$

## 2. Quy trình tính toán (Forward Pass)

Mục tiêu của bước Forward là tính ra dự đoán \(\hat{Y}\) từ dữ liệu \(X\), trọng số \(W\) và \(b\).

### Công thức

$$
\hat{Y}
\=
XW+b
$$

### Phân tích phép toán & Kích thước

**Nhân ma trận \(X\) và \(W\):**

$$
(N\times d)\cdot(d\times1)\rightarrow(N\times1)
$$

Cách tính: Hàng thứ \(i\) của \(X\) nhân vô hướng (dot product) với cột \(W\):

$$
x_{i1}w_1+x_{i2}w_2+\cdots+x_{id}w_d
$$

Kết quả tạo ra một vector cột kích thước \((N\times1)\).

**Cộng hệ số \(b\) (Broadcasting):**

$$
(N\times1)+(1\times1)\rightarrow(N\times1)
$$

Cách tính: Trong đại số tuyến tính chuẩn, không thể cộng một vector \((N\times1)\) với một số vô hướng \((1\times1)\). Tuy nhiên, trong toán học mảng (và NumPy/PyTorch), số \(b\) được tự động nhân bản (broadcast) thành một vector cột toàn giá trị \(b\) có kích thước \((N\times1)\):

$$
b\cdot\mathbf{1}_{N\times1}
$$

Sau đó cộng từng phần tử tương ứng.

$$
\hat{Y}
\=
\begin{bmatrix}
x_{11}w_1+x_{12}w_2+\cdots+x_{1d}w_d+b \\
x_{21}w_1+x_{22}w_2+\cdots+x_{2d}w_d+b \\
\vdots \\
x_{N1}w_1+x_{N2}w_2+\cdots+x_{Nd}w_d+b
\end{bmatrix}_{N\times1}
\=
\begin{bmatrix}
\hat{y}_1 \\
\hat{y}_2 \\
\vdots \\
\hat{y}_N
\end{bmatrix}_{N\times1}
$$

## 3. Nguồn gốc Hàm mất mát (Loss Function Derivation)

Tại sao Linear Regression lại dùng hàm MSE (Mean Squared Error - Trung bình bình phương sai số) mà không phải trị tuyệt đối hay mũ 4? Nguồn gốc của nó xuất phát từ Ước lượng hợp lý cực đại (Maximum Likelihood Estimation - MLE) trong xác suất thống kê.

### 3.1. Giả định nhiễu Gaussian

Ta giả định rằng giá trị thực tế \(y^{(i)}\) lệch khỏi giá trị tuyến tính lý tưởng một khoảng nhiễu ngẫu nhiên \(\epsilon^{(i)}\):

$$
y^{(i)}
\=
x^{(i)T}W+b+\epsilon^{(i)}
$$

Trong đó sai số \(\epsilon^{(i)}\) tuân theo phân phối chuẩn (Gaussian) có kỳ vọng bằng \(0\) và phương sai \(\sigma^2\):

$$
\epsilon^{(i)}\sim\mathcal{N}(0,\sigma^2)
$$

### 3.2. Hàm mật độ xác suất

Do đó, xác suất thu được \(y^{(i)}\) khi biết \(x^{(i)}\) tuân theo phân phối chuẩn với kỳ vọng là:

$$
\hat{y}^{(i)}
\=
x^{(i)T}W+b
$$

Hàm mật độ xác suất được viết là:

$$
P(y^{(i)}\mid x^{(i)};W,b)
\=
\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\left(
-\frac{(y^{(i)}-\hat{y}^{(i)})^2}{2\sigma^2}
\right)
$$

### 3.3. Hàm hợp lý (Likelihood Function)

Với \(N\) mẫu độc lập, xác suất đồng thời của toàn bộ dữ liệu là tích các xác suất thành phần:

$$
L(W,b)
\=
\prod_{i=1}^{N}
P(y^{(i)}\mid x^{(i)};W,b)
$$

### 3.4. Lấy Log-Likelihood

Để biến phép nhân phức tạp thành phép cộng và dễ lấy đạo hàm, ta lấy \(\ln\) hai vế:

$$
\ln L(W,b)
\=
\sum_{i=1}^{N}
\ln\left(
\frac{1}{\sqrt{2\pi\sigma^2}}
\right)
-
\frac{1}{2\sigma^2}
\sum_{i=1}^{N}
(y^{(i)}-\hat{y}^{(i)})^2
$$

### 3.5. Tối ưu hóa

Để cực đại hóa \(\ln L(W,b)\) (tìm \(W,b\) hợp lý nhất), vì cụm đầu tiên là hằng số và \(\sigma^2>0\), ta phải cực tiểu hóa cụm:

$$
\sum_{i=1}^{N}
(\hat{y}^{(i)}-y^{(i)})^2
$$

Chia trung bình cho \(N\) (hoặc \(2N\) để triệt tiêu số \(2\) khi đạo hàm), ta chính thức thu được hàm mất mát MSE:

$$
L(W,b)
\=
\frac{1}{2N}
\sum_{i=1}^{N}
(\hat{y}_i-y_i)^2
$$

### 3.6. Biểu diễn dưới dạng ma trận

Gọi vector sai số (Residual vector) là:

$$
E
\=
\hat{Y}-Y
$$

Vector \(E\) có kích thước \((N\times1)\).

Tổng bình phương các phần tử của một vector cột \(E\) chính là tích vô hướng của chuyển vị vector đó với chính nó (\(E^TE\)).

**Kích thước:**

$$
E^T:(1\times N),\qquad E:(N\times1)
$$

$$
(1\times N)\cdot(N\times1)\rightarrow(1\times1)
$$

Kết quả là một số thực duy nhất.

Do đó:

$$
L(W,b)
\=
\frac{1}{2N}
(\hat{Y}-Y)^T(\hat{Y}-Y)
$$

Tương đương:

$$
L(W,b)
\=
\frac{1}{2N}
\|XW+b-Y\|_2^2
$$

## 4. Cơ chế học (Backward Pass & Optimization)

Có 2 cách để mô hình "học" (tìm ra \(W\) và \(b\) tối ưu sao cho \(L\) nhỏ nhất).

## Cách 1: Học lặp bằng Gradient Descent (Dùng Đạo hàm chuỗi)

Ta cần tính đạo hàm riêng của hàm mất mát \(L\) theo \(W\) (ký hiệu \(\frac{\partial L}{\partial W}\)) và theo \(b\) (ký hiệu \(\frac{\partial L}{\partial b}\)).

Nguyên tắc vàng của giải tích ma trận: Ma trận gốc có kích thước nào thì đạo hàm của hàm vô hướng theo ma trận đó phải có kích thước y hệt.

- \(W\) có kích thước \((d\times1)\), do đó \(\frac{\partial L}{\partial W}\) phải có kích thước \((d\times1)\).
- \(b\) có kích thước \((1\times1)\), do đó \(\frac{\partial L}{\partial b}\) phải có kích thước \((1\times1)\).

### Bước 4.1: Tính đạo hàm trung gian theo dự đoán \(\hat{Y}\) (hoặc sai số \(E\))

Từ:

$$
L
\=
\frac{1}{2N}E^TE
$$

Lấy đạo hàm theo vector \(E\):

$$
\frac{\partial L}{\partial \hat{Y}}
\=
\frac{\partial L}{\partial E}
\=
\frac{1}{2N}\cdot2E
\=
\frac{1}{N}(\hat{Y}-Y)
$$

**Kiểm tra kích thước:** \(\frac{\partial L}{\partial \hat{Y}}\) có kích thước \((N\times1)\).

### Bước 4.2: Tính đạo hàm theo trọng số \(W\) (\(\frac{\partial L}{\partial W}\))

Theo quy tắc chuỗi (Chain Rule), vì:

$$
\hat{Y}
\=
XW+b
$$

Ta có \(\frac{\partial L}{\partial \hat{Y}}\) kích thước \((N\times1)\) và \(X\) kích thước \((N\times d)\).

Làm sao nhân hai ma trận này để ra kích thước \((d\times1)\) của \(W\)? Ta phải chuyển vị \(X\) thành \(X^T\) có kích thước \((d\times N)\), rồi lấy \(X^T\) nhân với \(\frac{\partial L}{\partial \hat{Y}}\):

$$
(d\times N)\cdot(N\times1)\rightarrow(d\times1)
$$

Do đó:

$$
\frac{\partial L}{\partial W}
\=
X^T\cdot\frac{\partial L}{\partial\hat{Y}}
\=
\frac{1}{N}X^T(\hat{Y}-Y)
$$

**Chứng minh giải tích chi tiết:**

Khai triển:

$$
L
\=
\frac{1}{2N}
(XW+b-Y)^T(XW+b-Y)
$$

Dùng tính chất đạo hàm dạng toàn phương:

$$
\frac{\partial}{\partial W}
(AW-c)^T(AW-c)
\=
2A^T(AW-c)
$$

Thay \(A=X\) và \(c=Y-b\), ta thu được chính xác:

$$
\frac{\partial L}{\partial W}
\=
\frac{1}{N}X^T(XW+b-Y)
$$

### Bước 4.3: Tính đạo hàm theo hệ số chệch \(b\) (\(\frac{\partial L}{\partial b}\))

Ở bước Forward, \(b\) được nhân với một vector toàn số \(1\), ký hiệu \(\mathbf{1}_{N\times1}\), để cộng vào \(XW\):

$$
\hat{Y}
\=
XW+\mathbf{1}_{N\times1}b
$$

Do đó, đạo hàm theo \(b\) sẽ là chuyển vị của \(\mathbf{1}_{N\times1}\) nhân với \(\frac{\partial L}{\partial\hat{Y}}\):

$$
\frac{\partial L}{\partial b}
\=
\mathbf{1}_{N\times1}^T
\cdot
\frac{\partial L}{\partial\hat{Y}}
$$

Suy ra:

$$
\frac{\partial L}{\partial b}
\=
\frac{1}{N}
\sum_{i=1}^{N}
(\hat{y}_i-y_i)
$$

**Kiểm tra kích thước:**

$$
(1\times N)\cdot(N\times1)\rightarrow(1\times1)
$$

Tức là tính trung bình cộng toàn bộ các phần tử của vector sai số \(E\).

### Bước 4.4: Cập nhật tham số (Parameter Update)

Sau khi có hướng dốc (Gradient), ta bước ngược chiều đạo hàm với tốc độ học \(\alpha\) (Learning Rate):

$$
W
\leftarrow
W-\alpha\frac{\partial L}{\partial W}
$$

$$
b
\leftarrow
b-\alpha\frac{\partial L}{\partial b}
$$

Lặp lại quá trình (Forward \(\rightarrow\) Loss \(\rightarrow\) Backward \(\rightarrow\) Update) qua nhiều vòng lặp (Epochs) cho đến khi đạo hàm tiến dần về \(0\).

## Cách 2: Nghiệm đóng (Normal Equation / Closed-form Solution)

Vì hàm MSE là một hàm lồi (Convex function - dạng parabol trong không gian nhiều chiều), nó chỉ có duy nhất một điểm cực tiểu toàn cục. Thay vì bước từng bước nhỏ bằng Gradient Descent, ta có thể cho đạo hàm bằng \(0\) và giải phương trình tìm thẳng ra nghiệm tối ưu trong 1 bước.

Để gộp chung \(W\) và \(b\) vào 1 ma trận duy nhất, ta ghép thêm một cột toàn số \(1\) vào đầu ma trận \(X\):

$$
\bar{X}
\=
[\mathbf{1}_{N\times1}\mid X]
$$

Kích thước:

$$
\bar{X}\in\mathbb{R}^{N\times(d+1)}
$$

Gộp bias và trọng số vào một vector tham số:

$$
\bar{W}
\=
\begin{bmatrix}
b \\
W
\end{bmatrix}
$$

Kích thước:

$$
\bar{W}\in\mathbb{R}^{(d+1)\times1}
$$

Khi đó:

$$
\hat{Y}
\=
\bar{X}\bar{W}
$$

Cho đạo hàm theo \(\bar{W}\) bằng vector không \(\mathbf{0}\):

$$
\frac{\partial L}{\partial\bar{W}}
\=
\frac{1}{N}\bar{X}^T(\bar{X}\bar{W}-Y)
\=
\mathbf{0}_{(d+1)\times1}
$$

Suy ra:

$$
\bar{X}^T(\bar{X}\bar{W}-Y)
\=
0
$$

Khai triển:

$$
\bar{X}^T\bar{X}\bar{W}-\bar{X}^TY
\=
0
$$

Chuyển vế:

$$
\bar{X}^T\bar{X}\bar{W}
\=
\bar{X}^TY
$$

**Kiểm tra kích thước:**

$$
\underbrace{\bar{X}^T\bar{X}}_{(d+1)\times(d+1)}
\underbrace{\bar{W}}_{(d+1)\times1}
\=
\underbrace{\bar{X}^TY}_{(d+1)\times1}
$$

Nếu ma trận vuông \(\bar{X}^T\bar{X}\) khả nghịch (invertible), nhân cả hai vế từ bên trái với ma trận nghịch đảo \((\bar{X}^T\bar{X})^{-1}\), ta được Phương trình chuẩn (Normal Equation):

$$
\bar{W}
\=
(\bar{X}^T\bar{X})^{-1}\bar{X}^TY
$$

**Kiểm tra kích thước:**

$$
((d+1)\times(d+1))
\cdot
((d+1)\times N)
\cdot
(N\times1)
\rightarrow
((d+1)\times1)
$$

Khớp tuyệt đối!

### Khi nào dùng cách nào?

Normal Equation tính ra ngay kết quả chính xác tuyệt đối nhưng phép nghịch đảo ma trận \((\bar{X}^T\bar{X})^{-1}\) tốn độ phức tạp thuật toán là \(O(d^3)\).

Nếu số đặc trưng \(d\) lên tới hàng chục nghìn, máy tính sẽ tràn bộ nhớ hoặc chạy cực chậm \(\rightarrow\) lúc đó bắt buộc dùng Gradient Descent.
