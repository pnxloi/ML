# Optimization: Chứng minh toán học của Batch Gradient Descent

## I. Cấu trúc không gian và thiết lập ma trận

Xét bài toán học có giám sát (*Supervised Learning*) với tập dữ liệu gồm \(N\) quan sát và \(d\) đặc trưng (*features*).

### 1. Kích thước (Dimensions) của các đối tượng

**Ma trận thiết kế (Design Matrix) \(X\)**

Mỗi hàng là một điểm dữ liệu, mỗi cột là một đặc trưng. Để thuận tiện cho việc đạo hàm mà không phải tách riêng hệ số chệch (*bias/intercept*) \(b\), ta thêm một cột toàn số \(1\) vào cuối ma trận \(X\):

$$
X =
\begin{bmatrix}
x_{11} & x_{12} & \dots & x_{1d} & 1 \\
x_{21} & x_{22} & \dots & x_{2d} & 1 \\
\vdots & \vdots & \ddots & \vdots & \vdots \\
x_{N1} & x_{N2} & \dots & x_{Nd} & 1
\end{bmatrix}
\in \mathbb{R}^{N \times (d+1)}
$$

**Vector tham số (Parameters Vector) \(\theta\)**

Bao gồm các trọng số \(w\) và hệ số chệch \(b\):

$$
\theta =
\begin{bmatrix}
w_1 \\
w_2 \\
\vdots \\
w_d \\
b
\end{bmatrix}
\in \mathbb{R}^{(d+1)\times 1}
$$

**Vector nhãn thực tế \(y\)**

$$
y =
\begin{bmatrix}
y_1 \\
y_2 \\
\vdots \\
y_N
\end{bmatrix}
\in \mathbb{R}^{N\times 1}
$$

**Vector giá trị dự đoán \(\hat{y}\)**

$$
\hat{y} = X\theta =
\begin{bmatrix}
x_1^T\theta \\
x_2^T\theta \\
\vdots \\
x_N^T\theta
\end{bmatrix}
\in \mathbb{R}^{N\times 1}
$$

Trong đó, \(x_i^T\) là hàng thứ \(i\) của ma trận \(X\), có kích thước \(1\times(d+1)\).

**Vector sai số \(e\)**

$$
e = \hat{y}-y = X\theta-y
\in \mathbb{R}^{N\times 1}
$$

## II. Xây dựng hàm mất mát (Cost Function)

Ta chọn hàm mất mát dựa trên sai số bình phương trung bình (*Mean Squared Error — MSE*). Hệ số \(\frac{1}{2}\) được đưa vào nhằm triệt tiêu hệ số \(2\) khi lấy đạo hàm cấp một.

Lưu ý: Theo định nghĩa thông thường, MSE bằng \(\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2\). Hàm dưới đây là một nửa MSE, nhưng việc thêm hệ số \(\frac{1}{2}\) không làm thay đổi vị trí các điểm cực tiểu.

$$
J(\theta)=\frac{1}{2N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
$$

Viết dưới dạng tích vô hướng và chuẩn Euclid (\(L_2\)-norm) của vector sai số \(e\):

$$
J(\theta)=\frac{1}{2N}\|e\|_2^2
=\frac{1}{2N}e^Te
$$

Thế biểu thức \(e=X\theta-y\) vào:

$$
\boxed{
J(\theta)=\frac{1}{2N}(X\theta-y)^T(X\theta-y)
}
$$

## III. Chứng minh chi tiết: Đạo hàm ma trận của hàm mất mát \(\nabla_\theta J(\theta)\)

Ta sẽ chứng minh theo hai cách: đạo hàm theo từng phần tử vô hướng (*Scalar Derivation / Index Notation*) và đạo hàm trực tiếp bằng đại số ma trận (*Matrix Calculus*).

### Cách 1: Đạo hàm theo từng phần tử (Index Notation)

Hàm mục tiêu được viết tường minh theo từng phần tử:

$$
J(\theta)=\frac{1}{2N}
\sum_{i=1}^{N}
\left(
\sum_{j=1}^{d+1}X_{ij}\theta_j-y_i
\right)^2
$$

Lấy đạo hàm riêng của \(J(\theta)\) theo một tham số cụ thể \(\theta_k\), với \(k\in\{1,\dots,d+1\}\).

Áp dụng quy tắc đạo hàm hàm hợp (*Chain Rule*):

$$
\frac{\partial(u^2)}{\partial\theta_k}
=2u\frac{\partial u}{\partial\theta_k}
$$

Ta có:

$$
\begin{aligned}
\frac{\partial J(\theta)}{\partial\theta_k}
&=\frac{1}{2N}\sum_{i=1}^{N}
2\left(
\sum_{j=1}^{d+1}X_{ij}\theta_j-y_i
\right)\\
&\qquad\cdot
\frac{\partial}{\partial\theta_k}
\left(
\sum_{j=1}^{d+1}X_{ij}\theta_j-y_i
\right)
\end{aligned}
$$

Xét thành phần bên trong đạo hàm:

$$
\frac{\partial}{\partial\theta_k}
\left(
\sum_{j=1}^{d+1}X_{ij}\theta_j-y_i
\right)=X_{ik}
$$

Bởi vì chỉ khi \(j=k\), đạo hàm của \(X_{ij}\theta_j\) theo \(\theta_k\) mới bằng \(X_{ik}\). Các trường hợp \(j\ne k\) và hằng số \(y_i\) đều có đạo hàm bằng \(0\).

Do đó:

$$
\begin{aligned}
\frac{\partial J(\theta)}{\partial\theta_k}
&=\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)X_{ik}\\
&=\frac{1}{N}\sum_{i=1}^{N}X_{ik}e_i
\end{aligned}
$$

**Nhận xét:** Tổng \(\sum_{i=1}^{N}X_{ik}e_i\) chính là tích vô hướng giữa cột thứ \(k\) của ma trận \(X\) (tức hàng thứ \(k\) của \(X^T\)) với vector sai số \(e\).

Gộp tất cả các đạo hàm riêng thành vector gradient:

$$
\nabla_\theta J(\theta)=
\begin{bmatrix}
\frac{\partial J}{\partial\theta_1}\\
\frac{\partial J}{\partial\theta_2}\\
\vdots\\
\frac{\partial J}{\partial\theta_{d+1}}
\end{bmatrix}
$$

Suy ra:

$$
\boxed{
\nabla_\theta J(\theta)
=\frac{1}{N}X^Te
=\frac{1}{N}X^T(X\theta-y)
}
$$

### Cách 2: Đạo hàm trực tiếp bằng đại số ma trận

Bắt đầu từ biểu thức hàm mất mát:

$$
J(\theta)=\frac{1}{2N}(X\theta-y)^T(X\theta-y)
$$

Áp dụng tính chất chuyển vị ma trận:

$$
(A-B)^T=A^T-B^T
$$

và

$$
(AB)^T=B^TA^T
$$

Ta được:

$$
\begin{aligned}
J(\theta)
&=\frac{1}{2N}\left((X\theta)^T-y^T\right)(X\theta-y)\\
&=\frac{1}{2N}\left(\theta^TX^T-y^T\right)(X\theta-y)
\end{aligned}
$$

Nhân phá ngoặc:

$$
\begin{aligned}
J(\theta)=\frac{1}{2N}\big(
&\theta^TX^TX\theta\\
&-\theta^TX^Ty\\
&-y^TX\theta\\
&+y^Ty
\big)
\end{aligned}
$$

**Phân tích hai số hạng ở giữa**

Xét số hạng \(\theta^TX^Ty\). Kích thước các ma trận khi nhân là:

$$
[1\times(d+1)]
[(d+1)\times N]
[N\times1]
=[1\times1]
$$

Đây là một đại lượng vô hướng.

Vì một số vô hướng bằng chính chuyển vị của nó, \(c=c^T\), nên:

$$
\begin{aligned}
(\theta^TX^Ty)^T
&=y^T(X^T)^T(\theta^T)^T\\
&=y^TX\theta
\end{aligned}
$$

Suy ra:

$$
\theta^TX^Ty=y^TX\theta
$$

Hai số hạng ở giữa bằng nhau, do đó có thể gộp lại:

$$
\boxed{
J(\theta)=\frac{1}{2N}
\left[
\theta^T(X^TX)\theta
-2(X^Ty)^T\theta
+y^Ty
\right]
}
$$

**Áp dụng các công thức vi phân ma trận**

Với vector cố định \(a\) và vector biến \(\theta\):

$$
\nabla_\theta(a^T\theta)=a
$$

Ở đây, \(a=X^Ty\), do đó:

$$
\nabla_\theta\left(2(X^Ty)^T\theta\right)=2X^Ty
$$

Với ma trận đối xứng \(A=X^TX\):

$$
\nabla_\theta(\theta^TA\theta)=2A\theta
=2(X^TX)\theta
$$

Với hằng số không phụ thuộc vào \(\theta\):

$$
\nabla_\theta(y^Ty)=0
$$

Lấy gradient theo \(\theta\):

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\frac{1}{2N}
\left(2X^TX\theta-2X^Ty+0\right)\\
&=\frac{1}{N}(X^TX\theta-X^Ty)
\end{aligned}
$$

Đặt thừa số chung \(X^T\):

$$
\boxed{
\nabla_\theta J(\theta)
=\frac{1}{N}X^T(X\theta-y)
\in\mathbb{R}^{(d+1)\times1}
}
$$

**Kiểm tra chiều ma trận**

- \(X^T\): kích thước \((d+1)\times N\).
- \(X\theta-y\): kích thước \(N\times1\).
- Kết quả tích:

$$
[(d+1)\times N][N\times1]
=(d+1)\times1
$$

Kích thước kết quả khớp hoàn toàn với kích thước của vector tham số \(\theta\).

Hai cách chứng minh đều dẫn đến cùng một công thức gradient:

$$
\boxed{
\nabla_\theta J(\theta)=\frac{1}{N}X^T(X\theta-y)
}
$$

## IV. Chứng minh: Tại sao hướng cập nhật phải là \(-\nabla_\theta J(\theta)\)?

Ta không tự nhiên gán hướng di chuyển là ngược gradient. Hướng này xuất phát từ bài toán tối ưu hóa tìm hướng giảm dốc nhất (*Steepest Descent Direction*).

Giả sử tại bước \(t\), ta đang ở vị trí \(\theta_t\). Ta muốn tìm một vector biến thiên \(\Delta\theta\) có độ dài cố định:

$$
\|\Delta\theta\|_2=\epsilon
$$

Trong đó, \(\epsilon>0\) là một khoảng dịch chuyển nhỏ. Mục tiêu là tìm hướng dịch chuyển khiến giá trị hàm số mới \(J(\theta_t+\Delta\theta)\) nhỏ nhất có thể trong các hướng có cùng độ dài.

### Bước 1: Khai triển chuỗi Taylor đa biến bậc 1

Khai triển \(J(\theta)\) quanh điểm \(\theta_t\):

$$
J(\theta_t+\Delta\theta)
=J(\theta_t)
+\nabla J(\theta_t)^T\Delta\theta
+\mathcal{O}(\|\Delta\theta\|_2^2)
$$

Khi \(\epsilon\to0\), số hạng bậc cao \(\mathcal{O}(\|\Delta\theta\|_2^2)\) có thể bỏ qua trong xấp xỉ bậc nhất.

Độ biến thiên của hàm mục tiêu là:

$$
\begin{aligned}
\Delta J
&=J(\theta_t+\Delta\theta)-J(\theta_t)\\
&\approx\nabla J(\theta_t)^T\Delta\theta
\end{aligned}
$$

### Bước 2: Thiết lập bài toán tối ưu tìm hướng

Để \(J\) giảm mạnh nhất theo xấp xỉ bậc nhất, ta cần tìm \(\Delta\theta\) sao cho tích vô hướng \(\nabla J(\theta_t)^T\Delta\theta\) đạt giá trị nhỏ nhất:

$$
\boxed{
\min_{\Delta\theta}
\ \nabla J(\theta_t)^T\Delta\theta
\quad
\text{với điều kiện }
\|\Delta\theta\|_2=\epsilon
}
$$

### Bước 3: Sử dụng bất đẳng thức Cauchy–Schwarz

Tích vô hướng giữa hai vector bất kỳ thỏa mãn bất đẳng thức Cauchy–Schwarz:

$$
\left|\nabla J(\theta_t)^T\Delta\theta\right|
\le
\|\nabla J(\theta_t)\|_2\|\Delta\theta\|_2
$$

Viết theo góc giữa hai vector:

$$
\begin{aligned}
\nabla J(\theta_t)^T\Delta\theta
&=\|\nabla J(\theta_t)\|_2
\|\Delta\theta\|_2\cos\phi\\
&=\epsilon\|\nabla J(\theta_t)\|_2\cos\phi
\end{aligned}
$$

Trong đó, \(\phi\) là góc giữa vector gradient \(\nabla J(\theta_t)\) và vector dịch chuyển \(\Delta\theta\).

Vì \(\cos\phi\in[-1,1]\), giá trị nhỏ nhất của biểu thức đạt được khi:

$$
\cos\phi=-1
\iff \phi=\pi\text{ rad}=180^\circ
$$

Điều này có nghĩa là vector \(\Delta\theta\) phải hoàn toàn ngược chiều với vector gradient \(\nabla J(\theta_t)\).

Khi \(\nabla J(\theta_t)\ne0\), hướng dịch chuyển tối ưu là:

$$
\boxed{
\Delta\theta^*
=-\epsilon
\frac{\nabla J(\theta_t)}
{\|\nabla J(\theta_t)\|_2}
}
$$

### Kết luận

Đặt bước nhảy:

$$
\eta=\frac{\epsilon}{\|\nabla J(\theta_t)\|_2}>0
$$

Hệ số chuẩn hóa được hấp thụ vào learning rate \(\eta\). Ta thu được quy tắc cập nhật tham số:

$$
\begin{aligned}
\theta_{t+1}
&=\theta_t+\Delta\theta^*\\
&=\theta_t-\eta\nabla J(\theta_t)
\end{aligned}
$$

Do đó:

$$
\boxed{
\theta_{t+1}=\theta_t-\eta\nabla J(\theta_t)
}
$$

Đây là quy tắc cập nhật cơ bản của Gradient Descent.

Lưu ý: Nếu \(\nabla J(\theta_t)=0\), hướng giảm dốc nhất không được xác định bằng công thức chuẩn hóa trên. Khi đó, gradient descent với quy tắc cập nhật thông thường sẽ giữ nguyên tham số tại bước đó.

## V. Chứng minh: Điều kiện toán học để thuật toán hội tụ (Giới hạn của Learning Rate \(\eta\))

Không phải cứ đi ngược hướng gradient là hàm số sẽ giảm. Nếu \(\eta\) quá lớn, thuật toán có thể nhảy qua vùng cực tiểu và khiến giá trị hàm mất mát tăng.

### 1. Định lý giảm bậc (Descent Lemma)

Giả sử gradient \(\nabla J(\theta)\) là hàm Lipschitz liên tục với hằng số \(L>0\), nghĩa là:

$$
\boxed{
\|\nabla J(\theta_1)-\nabla J(\theta_2)\|_2
\le L\|\theta_1-\theta_2\|_2,
\quad\forall\theta_1,\theta_2
}
$$

Điều kiện này giới hạn mức độ thay đổi của gradient khi tham số thay đổi. Đối với hàm khả vi hai lần, nếu chuẩn toán tử của Hessian bị chặn trên bởi \(L\), điều kiện gradient Lipschitz được thỏa mãn.

Định lý giảm bậc cho biết:

$$
\boxed{
J(\theta_{t+1})
\le J(\theta_t)
+\nabla J(\theta_t)^T(\theta_{t+1}-\theta_t)
+\frac{L}{2}\|\theta_{t+1}-\theta_t\|_2^2
}
$$

Đây là bất đẳng thức nền tảng để chứng minh giới hạn của learning rate.

### 2. Thế quy tắc cập nhật vào bất đẳng thức

Theo quy tắc Gradient Descent:

$$
\theta_{t+1}-\theta_t=-\eta\nabla J(\theta_t)
$$

Thế vào bất đẳng thức giảm bậc:

$$
\begin{aligned}
J(\theta_{t+1})
\le{}&J(\theta_t)
+\nabla J(\theta_t)^T
\big(-\eta\nabla J(\theta_t)\big)\\
&+\frac{L}{2}
\big\|-\eta\nabla J(\theta_t)\big\|_2^2
\end{aligned}
$$

Vì:

$$
\nabla J(\theta_t)^T\nabla J(\theta_t)
=\|\nabla J(\theta_t)\|_2^2
$$

và:

$$
\|-\eta\nabla J(\theta_t)\|_2^2
=\eta^2\|\nabla J(\theta_t)\|_2^2
$$

nên:

$$
\begin{aligned}
J(\theta_{t+1})
\le{}&J(\theta_t)
-\eta\|\nabla J(\theta_t)\|_2^2\\
&+\frac{L\eta^2}{2}\|\nabla J(\theta_t)\|_2^2
\end{aligned}
$$

Nhóm các số hạng chứa \(\|\nabla J(\theta_t)\|_2^2\):

$$
\boxed{
J(\theta_{t+1})
\le J(\theta_t)
-\eta\left(1-\frac{L\eta}{2}\right)
\|\nabla J(\theta_t)\|_2^2
}
$$

### 3. Điều kiện đủ để hàm mất mát giảm đơn điệu

Để bất đẳng thức trên bảo đảm giá trị hàm mất mát giảm nghiêm ngặt sau mỗi bước lặp khi \(\nabla J(\theta_t)\ne0\), cần có:

$$
\eta\left(1-\frac{L\eta}{2}\right)>0
$$

Do \(\eta>0\), điều kiện tương đương với:

$$
\begin{aligned}
1-\frac{L\eta}{2}&>0\\
\frac{L\eta}{2}&<1\\
\eta&<\frac{2}{L}
\end{aligned}
$$

Suy ra điều kiện đủ là:

$$
\boxed{
0<\eta<\frac{2}{L}
}
$$

Trong phạm vi giả thiết gradient Lipschitz, điều kiện này bảo đảm \(J(\theta_{t+1})<J(\theta_t)\) tại mọi bước mà gradient khác \(0\).

**Lưu ý về tính chất toán học:** Đây là điều kiện đủ suy ra từ định lý giảm bậc, không phải điều kiện cần và đủ cho mọi hàm mất mát. Một giá trị \(\eta\) nằm ngoài khoảng trên vẫn có thể làm giảm hàm mất mát tại một số bước cụ thể, nhưng bất đẳng thức này không còn bảo đảm điều đó.

### 4. Lựa chọn learning rate từ bất đẳng thức giảm bậc

Từ kết quả đã chứng minh:

$$
J(\theta_{t+1})
\le J(\theta_t)
-\left(\eta-\frac{L\eta^2}{2}\right)
\|\nabla J(\theta_t)\|_2^2
$$

Đặt:

$$
f(\eta)=\eta-\frac{L\eta^2}{2}
$$

Để cực đại hóa mức giảm được bảo đảm bởi bất đẳng thức trên, ta tìm cực đại của \(f(\eta)\):

$$
f'(\eta)=1-L\eta
$$

Cho \(f'(\eta)=0\):

$$
\begin{aligned}
1-L\eta&=0\\
\eta^*&=\frac{1}{L}
\end{aligned}
$$

Vì:

$$
f''(\eta)=-L<0
$$

nên \(f(\eta)\) đạt cực đại tại:

$$
\boxed{\eta^*=\frac{1}{L}}
$$

Giá trị này tối đa hóa mức giảm được bảo đảm bởi bất đẳng thức giảm bậc. Nó không nhất thiết là learning rate tối ưu về tốc độ hội tụ thực tế trong mọi bài toán.

### 5. Xác định hằng số Lipschitz \(L\) đối với Linear Regression

Với hàm mất mát:

$$
J(\theta)=\frac{1}{2N}(X\theta-y)^T(X\theta-y)
$$

Gradient là:

$$
\nabla J(\theta)=\frac{1}{N}X^T(X\theta-y)
$$

Lấy đạo hàm cấp hai theo \(\theta\), ta thu được ma trận Hessian:

$$
\boxed{
H=\nabla^2J(\theta)=\frac{1}{N}X^TX
}
$$

Ma trận Hessian không phụ thuộc vào \(\theta\) và là ma trận đối xứng nửa xác định dương, vì:

$$
v^THv
=\frac{1}{N}\|Xv\|_2^2
\ge0,\quad\forall v
$$

Do đó, các giá trị riêng của \(H\) đều không âm. Hằng số Lipschitz nhỏ nhất của gradient theo chuẩn Euclid là giá trị riêng lớn nhất của Hessian:

$$
\boxed{
L=\lambda_{\max}\left(\frac{1}{N}X^TX\right)
}
$$

Tương đương:

$$
L=\frac{\sigma_{\max}(X)^2}{N}
$$

trong đó \(\sigma_{\max}(X)\) là giá trị kỳ dị lớn nhất của ma trận \(X\).

Vì vậy, giới hạn learning rate được xác định bởi:

$$
\boxed{
0<\eta<
\frac{2}{
\lambda_{\max}\left(\frac{1}{N}X^TX\right)
}
}
$$

Điều kiện này áp dụng khi \(L>0\).

Đối với hàm mất mát Linear Regression dạng toàn phương lồi này, điều kiện trên bảo đảm hàm mất mát giảm ở mỗi bước nếu gradient khác \(0\), đồng thời Gradient Descent với learning rate cố định sẽ hội tụ đến một điểm cực tiểu. Nếu \(X\) không có đủ hạng cột, điểm cực tiểu có thể không duy nhất về mặt tham số.

## VI. Tổng hợp quy tắc cập nhật Batch Gradient Descent (BGD)

Từ công thức gradient đã chứng minh:

$$
\nabla_\theta J(\theta_t)
=\frac{1}{N}X^T(X\theta_t-y)
$$

Thế vào quy tắc cập nhật Gradient Descent:

$$
\theta_{t+1}
=\theta_t-\eta\nabla_\theta J(\theta_t)
$$

Ta thu được quy tắc cập nhật của Batch Gradient Descent:

$$
\boxed{
\theta_{t+1}
=\theta_t-\frac{\eta}{N}X^T(X\theta_t-y)
}
$$

Chữ **Batch** thể hiện ở chỗ toàn bộ ma trận dữ liệu:

$$
X\in\mathbb{R}^{N\times(d+1)}
$$

gồm tất cả \(N\) mẫu đều tham gia trực tiếp vào phép nhân ma trận:

$$
X^T(X\theta_t-y)
$$

tại mỗi bước cập nhật. Thuật toán không chỉ sử dụng một mẫu riêng lẻ hoặc một tập con ngẫu nhiên của dữ liệu để tính gradient.

Khi:

$$
\nabla_\theta J(\theta_t)\to0
$$

thì với learning rate cố định \(\eta>0\):

$$
-\eta\nabla_\theta J(\theta_t)\to0
$$

Do đó, bước nhảy của tham số có xu hướng tiến về \(0\). Với hàm mất mát MSE của Linear Regression, đây là dấu hiệu thuật toán tiến gần đến một điểm dừng của hàm mục tiêu. Vì hàm mất mát là hàm lồi, mọi điểm dừng đều là điểm cực tiểu toàn cục.

Tuy nhiên, cần phân biệt giữa việc gradient tiến về \(0\) và việc tham số đã đạt chính xác nghiệm tối ưu. Trong thực tế, thuật toán thường được dừng khi gradient hoặc độ thay đổi của hàm mất mát đủ nhỏ theo một ngưỡng dung sai.
