# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát trong tập huấn luyện | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng đầu vào gốc | Vô hướng | $$\mathbb{N}^*$$ |
| $$D$$ | Số chiều của không gian Hilbert tái tạo (RKHS $$\mathcal{H}$$) | Vô hướng | $$D\in\mathbb{N}^*\cup\{\infty\}$$ |
| $$N_*$$ | Số lượng mẫu kiểm tra cần dự đoán | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu đầu vào tập huấn luyện (Design Matrix) | $$(N\times d)$$ | $$\mathbb{R}^{N\times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu huấn luyện thứ $$i$$ | $$(d\times 1)$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$X_*$$ | Ma trận dữ liệu tập kiểm tra | $$(N_*\times d)$$ | $$\mathbb{R}^{N_*\times d}$$ |
| $$Y$$ | Vector biến mục tiêu thực tế (liên tục) | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$\Phi(X)$$ | Ma trận dữ liệu sau khi ánh xạ vào không gian $$\mathcal{H}$$ | $$(N\times D)$$ | $$\mathbb{R}^{N\times D}$$ |
| $$\phi(x)$$ | Ánh xạ đặc trưng phi tuyến của vector $$x$$ | $$(D\times 1)$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$w$$ | Vector trọng số trong không gian Hilbert | $$(D\times 1)$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$\alpha$$ | Vector hệ số đối ngẫu của Kernel Ridge Regression | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$K$$ | Ma trận hạt nhân Gram huấn luyện ($$K_{ij}=k(x_i,x_j)$$) | $$(N\times N)$$ | $$\mathbb{S}_{++}^N$$ hoặc $$\mathbb{S}_+^N$$ |
| $$K_*$$ | Ma trận hạt nhân giữa tập kiểm tra và tập huấn luyện | $$(N_*\times N)$$ | $$\mathbb{R}^{N_*\times N}$$ |
| $$k(x)$$ | Vector hạt nhân giữa điểm mới $$x$$ với $$N$$ mẫu huấn luyện | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$\lambda$$ | Siêu tham số điều chuẩn Tikhonov ($$L_2$$ Regularization) | Vô hướng | $$\mathbb{R}^+$$ |
| $$\hat{Y}$$ | Vector dự đoán trên tập huấn luyện | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$\hat{Y}_*$$ | Vector dự đoán trên tập kiểm tra | $$(N_*\times 1)$$ | $$\mathbb{R}^{N_*\times 1}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

### Ma trận dữ liệu đầu vào $$X$$ và ma trận đặc trưng Hilbert $$\Phi(X)$$

$$X=\begin{bmatrix}x_1^T\\x_2^T\\\vdots\\x_N^T\end{bmatrix}=\begin{bmatrix}x_{11}&x_{12}&\cdots&x_{1d}\\x_{21}&x_{22}&\cdots&x_{2d}\\\vdots&\vdots&\ddots&\vdots\\x_{N1}&x_{N2}&\cdots&x_{Nd}\end{bmatrix}\in\mathbb{R}^{N\times d},\quad\Phi(X)=\begin{bmatrix}\phi(x_1)^T\\\phi(x_2)^T\\\vdots\\\phi(x_N)^T\end{bmatrix}\in\mathbb{R}^{N\times D}$$

### Vector nhãn thực tế $$Y$$ và vector tham số đối ngẫu $$\alpha$$

$$Y=\begin{bmatrix}y_1\\y_2\\\vdots\\y_N\end{bmatrix}\in\mathbb{R}^{N\times 1},\quad\alpha=\begin{bmatrix}\alpha_1\\\alpha_2\\\vdots\\\alpha_N\end{bmatrix}\in\mathbb{R}^{N\times 1}$$

### Ma trận hạt nhân Gram $$K\in\mathbb{S}_+^{N\times N}$$ biểu diễn toàn bộ các tích vô hướng trong $$\mathcal{H}$$

$$K=\begin{bmatrix}k(x_1,x_1)&k(x_1,x_2)&\cdots&k(x_1,x_N)\\k(x_2,x_1)&k(x_2,x_2)&\cdots&k(x_2,x_N)\\\vdots&\vdots&\ddots&\vdots\\k(x_N,x_1)&k(x_N,x_2)&\cdots&k(x_N,x_N)\end{bmatrix}=\Phi(X)\Phi(X)^T$$

### Ma trận hạt nhân kiểm tra chéo $$K_*\in\mathbb{R}^{N_*\times N}$$

$$K_*=\begin{bmatrix}k(x_{*,1},x_1)&k(x_{*,1},x_2)&\cdots&k(x_{*,1},x_N)\\k(x_{*,2},x_1)&k(x_{*,2},x_2)&\cdots&k(x_{*,2},x_N)\\\vdots&\vdots&\ddots&\vdots\\k(x_{*,N_*},x_1)&k(x_{*,N_*},x_2)&\cdots&k(x_{*,N_*},x_N)\end{bmatrix}=\Phi(X_*)\Phi(X)^T$$

# 2. Quy trình tính toán (Forward Pass)

## Cấu trúc giải tích của các Hàm Hạt nhân Kinh điển (Kernel Functions)

Mỗi hàm hạt nhân $$k:\mathbb{R}^d\times\mathbb{R}^d\to\mathbb{R}$$ tính toán trực tiếp tích vô hướng $$k(x,z)=\langle\phi(x),\phi(z)\rangle_{\mathcal{H}}$$.

### Hạt nhân Tuyến tính (Linear Kernel)

$$k_{\mathrm{Linear}}(x,z)=x^Tz+c,\quad c\geq 0$$

Khi $$c=0$$, ánh xạ $$\phi(x)=x$$, số chiều $$D=d$$.

### Hạt nhân Đa thức (Polynomial Kernel bậc $$p\in\mathbb{N}^*$$)

$$k_{\mathrm{Poly}}(x,z)=(x^Tz+c)^p,\quad c\geq 0$$

Sử dụng khai triển đa thức Leibniz, hạt nhân này tương đương với tích vô hướng của vector chứa toàn bộ các đơn thức có bậc từ $$0$$ đến $$p$$. Số chiều không gian Hilbert là:

$$D=\binom{d+p}{p}$$

### Hạt nhân Hàm Cơ sở Bán kính (Radial Basis Function - RBF / Gaussian Kernel)

$$k_{\mathrm{RBF}}(x,z)=\exp(-\gamma\|x-z\|_2^2)=\exp\left(-\frac{\|x-z\|_2^2}{2\sigma^2}\right),\quad\gamma=\frac{1}{2\sigma^2}>0$$

Không gian đặc trưng tương ứng là không gian hàm bình phương khả tích có số chiều vô hạn ($$D=\infty$$).

## Biểu diễn Quy trình Dự đoán (Forward Inference) của Kernel Ridge Regression

Theo Định lý Biểu diễn (Representer Theorem), vector trọng số nguyên thủy tối ưu $$w^*\in\mathcal{H}$$ được biểu diễn dưới dạng tổ hợp tuyến tính của các điểm dữ liệu huấn luyện:

$$w^*=\sum_{i=1}^{N}\alpha_i\phi(x_i)=\Phi(X)^T\alpha$$

Dự đoán cho một điểm dữ liệu đơn lẻ $$x\in\mathbb{R}^d$$:

$$\hat{y}=f(x)=\langle w^*,\phi(x)\rangle_{\mathcal{H}}=\left(\sum_{i=1}^{N}\alpha_i\phi(x_i)\right)^T\phi(x)=\sum_{i=1}^{N}\alpha_i\langle\phi(x_i),\phi(x)\rangle_{\mathcal{H}}=\sum_{i=1}^{N}\alpha_i k(x_i,x)$$

Dưới dạng vector:

$$\hat{y}=k(x)^T\alpha$$

Với:

$$k(x)=\begin{bmatrix}k(x_1,x)\\k(x_2,x)\\\vdots\\k(x_N,x)\end{bmatrix}\in\mathbb{R}^{N\times 1}$$

Dự đoán đồng thời trên toàn bộ tập kiểm tra $$X_*\in\mathbb{R}^{N_*\times d}$$:

$$\hat{Y}_*=\Phi(X_*)w^*=\Phi(X_*)\Phi(X)^T\alpha=K_*\alpha$$

## Chiếu kích thước (Dimension Tracking)

Điểm đơn lẻ:

$$\hat{y}=\underbrace{k(x)^T}_{(1\times N)}\cdot\underbrace{\alpha}_{(N\times 1)}\longrightarrow(1\times 1)$$

Tập kiểm tra:

$$\hat{Y}_*=\underbrace{K_*}_{(N_*\times N)}\cdot\underbrace{\alpha}_{(N\times 1)}\longrightarrow(N_*\times 1)$$

Tập huấn luyện:

$$\hat{Y}=\underbrace{K}_{(N\times N)}\cdot\underbrace{\alpha}_{(N\times 1)}\longrightarrow(N\times 1)$$

## Ý nghĩa toán học và hình học

**Tính chất Tái tạo (Reproducing Property):** Không gian $$\mathcal{H}$$ cùng với hạt nhân $$k$$ thỏa mãn:

$$\langle f,k(\cdot,x)\rangle_{\mathcal{H}}=f(x),\quad\forall f\in\mathcal{H}$$

Giá trị của hàm tại điểm $$x$$ chính là phép chiếu trực giao trong không gian Hilbert của hàm $$f$$ lên hàm hạt nhân định vị tại $$x$$.

**Nội suy và Làm mịn (Smoothing Spline Analogy):** Giá trị dự đoán $$\hat{y}$$ tại $$x$$ là tổ hợp có trọng số của các giá trị hạt nhân $$k(x_i,x)$$. Với RBF Kernel, trọng số $$k(x_i,x)$$ đóng vai trò là độ đo độ tương đồng hình học theo chuẩn Euclid: các mẫu huấn luyện $$x_i$$ càng gần $$x$$ thì đóng góp càng lớn vào giá trị dự đoán, tạo ra một mặt cong hồi quy trơn lồi trong không gian đầu vào.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## 3.1. Bài toán Gốc trong Không gian Hilbert Nguyên thủy (Primal Formulation)

Ridge Regression tổng quát trong không gian Hilbert $$\mathcal{H}$$ cực tiểu hóa tổng sai số bình phương kết hợp số hạng điều chuẩn $$L_2$$ (Tikhonov Regularization):

$$J(w)=\frac{1}{2}\sum_{i=1}^{N}\left(y_i-\langle w,\phi(x_i)\rangle_{\mathcal{H}}\right)^2+\frac{\lambda}{2}\|w\|_{\mathcal{H}}^2$$

Với $$\lambda>0$$ là tham số điều chuẩn nhằm kiểm soát độ phức tạp mô hình.

Biểu diễn dạng ma trận trong không gian $$\mathcal{H}$$:

$$J(w)=\frac{1}{2}\|Y-\Phi(X)w\|_2^2+\frac{\lambda}{2}w^Tw=\frac{1}{2}(Y-\Phi w)^T(Y-\Phi w)+\frac{\lambda}{2}w^Tw$$

## 3.2. Suy dẫn Hàm Mục tiêu thông qua Định lý Biểu diễn (Representer Theorem)

**Định lý:** Không gian Hilbert $$\mathcal{H}$$ có thể phân rã thành tổng trực tiếp của không gian con sinh bởi dữ liệu $$S=\operatorname{span}\{\phi(x_1),\ldots,\phi(x_N)\}$$ và phần bù trực giao $$S^\perp$$:

$$w=w_{\parallel}+w_{\perp},\quad w_{\parallel}\in S,\quad w_{\perp}\in S^\perp$$

Do $$w_{\perp}\perp\phi(x_i)$$ với mọi $$i=1,\ldots,N$$:

$$\begin{aligned}\langle w,\phi(x_i)\rangle&=\langle w_{\parallel}+w_{\perp},\phi(x_i)\rangle\\&=\langle w_{\parallel},\phi(x_i)\rangle+\underbrace{\langle w_{\perp},\phi(x_i)\rangle}_{=0}\\&=\langle w_{\parallel},\phi(x_i)\rangle\end{aligned}$$

Thành phần $$w_{\perp}$$ hoàn toàn không ảnh hưởng đến sai số dự đoán trên tập dữ liệu.

Tuy nhiên, xét số hạng chuẩn hóa:

$$\|w\|_{\mathcal{H}}^2=\|w_{\parallel}+w_{\perp}\|_{\mathcal{H}}^2=\|w_{\parallel}\|_{\mathcal{H}}^2+\|w_{\perp}\|_{\mathcal{H}}^2\geq\|w_{\parallel}\|_{\mathcal{H}}^2$$

Đẳng thức xảy ra khi và chỉ khi $$w_{\perp}=0$$. Do đó, vector $$w$$ tối thiểu hóa hàm mất mát bắt buộc phải thuộc $$S$$:

$$w^*=\sum_{i=1}^{N}\alpha_i\phi(x_i)=\Phi(X)^T\alpha,\quad\alpha\in\mathbb{R}^{N\times 1}$$

## 3.3. Thiết lập Hàm Mục tiêu Đối ngẫu theo $$\alpha$$

Thế $$w=\Phi(X)^T\alpha$$ vào hàm mất mát nguyên thủy:

**Sai số dự đoán:**

$$Y-\Phi(X)w=Y-\Phi(X)\Phi(X)^T\alpha=Y-K\alpha$$

**Số hạng điều chuẩn:**

$$\|w\|_{\mathcal{H}}^2=w^Tw=(\Phi(X)^T\alpha)^T(\Phi(X)^T\alpha)=\alpha^T\Phi(X)\Phi(X)^T\alpha=\alpha^TK\alpha$$

Ta thu được hàm mất mát Kernel Ridge Regression (KRR) thuần túy theo vector đối ngẫu $$\alpha$$:

### 1. Dạng tổng đại số

$$J(\alpha)=\frac{1}{2}\sum_{i=1}^{N}\left(y_i-\sum_{j=1}^{N}K_{ij}\alpha_j\right)^2+\frac{\lambda}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_jK_{ij}$$

### 2. Dạng vector hóa ma trận

$$J(\alpha)=\frac{1}{2}(Y-K\alpha)^T(Y-K\alpha)+\frac{\lambda}{2}\alpha^TK\alpha$$

**Khai triển đại số ma trận:**

$$J(\alpha)=\frac{1}{2}\left[Y^TY-2Y^TK\alpha+\alpha^TK^2\alpha\right]+\frac{\lambda}{2}\alpha^TK\alpha$$

**Kiểm tra kích thước vô hướng:**

$$J(\alpha)=\underbrace{\frac{1}{2}\underbrace{(Y-K\alpha)^T}_{(1\times N)}\underbrace{(Y-K\alpha)}_{(N\times 1)}}_{\longrightarrow(1\times 1)}+\underbrace{\frac{\lambda}{2}\underbrace{\alpha^T}_{(1\times N)}\underbrace{K}_{(N\times N)}\underbrace{\alpha}_{(N\times 1)}}_{\longrightarrow(1\times 1)}$$

# 4. Cơ chế Học & Tối ưu hóa (Gradient Derivation & Closed-form Solution)

## Suy dẫn Gradient bằng Giải tích Ma trận

Hàm mục tiêu $$J(\alpha)$$ là hàm khả vi bậc hai liên tục. Lấy vi phân toàn phần bậc nhất $$dJ$$ theo vector $$\alpha$$:

$$dJ(\alpha)=-(Y-K\alpha)^TK\,d\alpha+\lambda\alpha^TK\,d\alpha$$

Chuyển vị về dạng gradient:

$$\nabla_{\alpha}J=-K(Y-K\alpha)+\lambda K\alpha=-KY+K^2\alpha+\lambda K\alpha$$

Nhóm thừa số chung ma trận $$K$$:

$$\nabla_{\alpha}J=K(K\alpha+\lambda\alpha-Y)=K((K+\lambda I_N)\alpha-Y)$$

## Kiểm tra tính tương thích kích thước (Dimension Matching)

$$\nabla_{\alpha}J=\underbrace{K}_{(N\times N)}\left(\underbrace{\underbrace{K}_{(N\times N)}+\underbrace{\lambda I_N}_{(N\times N)}}_{(N\times N)}\underbrace{\alpha}_{(N\times 1)}-\underbrace{Y}_{(N\times 1)}\right)=(N\times 1)\equiv\operatorname{shape}(\alpha)$$

## Giải Phương trình Điểm dừng tìm Nghiệm đóng (Closed-form Solution)

Điều kiện cần và đủ cho điểm cực tiểu toàn cục:

$$\nabla_{\alpha}J=0\iff K((K+\lambda I_N)\alpha-Y)=0_N$$

Phương trình trên thỏa mãn với mọi $$K$$ khi và chỉ khi biểu thức trong ngoặc triệt tiêu:

$$(K+\lambda I_N)\alpha=Y$$

Vì ma trận Gram $$K$$ là ma trận đối xứng xác định bán dương ($$K\in\mathbb{S}_+^N$$) và $$\lambda>0$$:

Mọi giá trị riêng của $$K$$ thỏa mãn $$\mu_i\geq 0$$.

Các giá trị riêng của ma trận $$K+\lambda I_N$$ là $$\mu_i+\lambda\geq\lambda>0$$.

Do đó ma trận $$K+\lambda I_N$$ là xác định dương nghiêm ngặt ($$K+\lambda I_N\in\mathbb{S}_{++}^N$$) và luôn luôn khả nghịch.

Nhân hai vế với ma trận nghịch đảo $$ (K+\lambda I_N)^{-1}$$, ta thu được Nghiệm đóng giải tích chính xác (Exact Closed-form Solution):

$$\alpha^*=(K+\lambda I_N)^{-1}Y$$

**Kiểm tra kích thước nghiệm**

$$\alpha^*=\underbrace{(K+\lambda I_N)^{-1}}_{(N\times N)}\cdot\underbrace{Y}_{(N\times 1)}=(N\times 1)\equiv\operatorname{shape}(\alpha)$$

## Hàm Dự đoán Tổng quát dạng Đóng

Thay $$\alpha^*$$ vào biểu thức dự đoán trên tập kiểm tra $$X_*$$:

$$\hat{Y}_*=K_*(K+\lambda I_N)^{-1}Y$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Bản chất Đại số: Phép Biến đổi Đối ngẫu Woodbury giữa Primal và Dual

Trong bài toán Ridge Regression tuyến tính gốc trên ma trận đặc trưng $$\Phi\in\mathbb{R}^{N\times D}$$:

**Nghiệm nguyên thủy (Primal):**

$$w^*=(\Phi^T\Phi+\lambda I_D)^{-1}\Phi^TY$$

**Nghiệm đối ngẫu (Dual - Kernel):**

$$w^*=\Phi^T\alpha^*=\Phi^T(\Phi\Phi^T+\lambda I_N)^{-1}Y$$

Hai dạng nghiệm này tương đương đại số tuyệt đối thông qua Đồng nhất thức Đảo ma trận (Push-through Identity):

$$(\Phi^T\Phi+\lambda I_D)^{-1}\Phi^T\equiv\Phi^T(\Phi\Phi^T+\lambda I_N)^{-1}$$

**Chứng minh giải tích:**

$$(\Phi^T\Phi+\lambda I_D)\Phi^T=\Phi^T\Phi\Phi^T+\lambda\Phi^T=\Phi^T(\Phi\Phi^T+\lambda I_N)$$

Nhân bên trái với $$ (\Phi^T\Phi+\lambda I_D)^{-1}$$ và bên phải với $$ (\Phi\Phi^T+\lambda I_N)^{-1}$$:

$$\Phi^T(\Phi\Phi^T+\lambda I_N)^{-1}=(\Phi^T\Phi+\lambda I_D)^{-1}\Phi^T\quad\text{(đpcm)}$$

| Tiêu chí so sánh | Primal Ridge Regression | Kernel Ridge Regression (Dual) |
|---|---|---|
| Không gian giải ma trận | Không gian đặc trưng $$\mathbb{R}^D$$ | Không gian số lượng mẫu $$\mathbb{R}^N$$ |
| Kích thước ma trận cần nghịch đảo | $$(D\times D)$$ | $$(N\times N)$$ |
| Độ phức tạp tính toán (Đào tạo) | $$O(ND^2+D^3)$$ | $$O(dN^2+N^3)$$ |
| Độ phức tạp bộ nhớ | $$O(D^2)$$ | $$O(N^2)$$ |
| Khi $$D\ll N$$ (Dữ liệu lớn, số chiều thấp) | Rất tối ưu | Kém hiệu quả |
| Khi $$D\gg N$$ hoặc $$D=\infty$$ (RBF, Poly) | Không khả thi | Vượt trội (độc lập hoàn toàn với $$D$$) |

## Định lý Mercer và Tính Xác định Dương của Hạt nhân

Không phải mọi hàm hai biến đối xứng $$k(x,z)$$ đều là một hàm hạt nhân hợp lệ.

**Định lý Mercer (1909):** Cho $$k(x,z)$$ là hàm liên tục xác định trên miền compact $$\mathcal{X}\times\mathcal{X}$$. Hàm $$k$$ biểu diễn được dưới dạng tích vô hướng trong một không gian Hilbert $$\mathcal{H}$$:

$$k(x,z)=\sum_{j=1}^{\infty}\lambda_j e_j(x)e_j(z),\quad\lambda_j>0$$

Khi và chỉ khi toán tử tích phân liên kết $$T_k:L_2(\mathcal{X})\to L_2(\mathcal{X})$$:

$$(T_kf)(x)=\int_{\mathcal{X}}k(x,z)f(z)\,dz$$

Là toán tử tự liên hợp và xác định bán dương:

$$\int_{\mathcal{X}}\int_{\mathcal{X}}k(x,z)f(x)f(z)\,dx\,dz\geq 0,\quad\forall f\in L_2(\mathcal{X})$$

**Hệ quả trên ma trận:** Với bất kỳ tập hữu hạn $$N$$ điểm $$\{x_1,\ldots,x_N\}$$, ma trận Gram tương ứng $$K\in\mathbb{R}^{N\times N}$$ bắt buộc phải là ma trận đối xứng xác định bán dương ($$K\succeq 0$$):

$$v^TKv=\sum_{i=1}^{N}\sum_{j=1}^{N}v_iv_jk(x_i,x_j)\geq 0,\quad\forall v\in\mathbb{R}^N$$

Tính chất này đảm bảo tính lồi nghiêm ngặt của hàm mục tiêu KRR và sự tồn tại duy nhất của nghiệm đóng.

## Sự tương đương giữa Kernel Ridge Regression và Gaussian Process Regression (GPR)

Kernel Ridge Regression và Quá trình Gaussian (Gaussian Process Regression) có sự tương đồng giải tích:

Đặt mô hình GPR với hàm kỳ vọng tiên nghiệm bằng $$0$$ và hàm hiệp phương sai $$k(x,z)$$, cùng phương sai nhiễu $$\sigma_n^2$$:

$$y=f(x)+\epsilon,\quad\epsilon\sim\mathcal{N}(0,\sigma_n^2),\quad f\sim\mathrm{GP}(0,k(\cdot,\cdot))$$

Kỳ vọng hậu nghiệm của phân phối Gaussian tại điểm mới $$x_*$$:

$$\mathbb{E}[f(x_*)\mid X,Y,x_*]=k(x_*)^T(K+\sigma_n^2I_N)^{-1}Y$$

Đối chiếu với KRR: Bằng cách đồng nhất tham số điều chuẩn Tikhonov với phương sai nhiễu:

$$\lambda\equiv\sigma_n^2$$

Dự đoán điểm của KRR trùng khớp hoàn toàn với Kỳ vọng Hậu nghiệm (Posterior Mean) của Gaussian Process Regression.

**Điểm khác biệt cốt lõi:** GPR cung cấp thêm ma trận hiệp phương sai hậu nghiệm để ước lượng khoảng tin cậy (Uncertainty Quantification):

$$\operatorname{Var}(f_*)=k(x_*,x_*)-k(x_*)^T(K+\sigma_n^2I_N)^{-1}k(x_*)$$

Trong khi KRR thuần túy là một thuật toán ước lượng điểm không mang bản chất xác suất suy diễn đầy đủ.

## KRR vs. Support Vector Regression (SVR): Tính Dày đặc vs. Tính Thưa

| Tiêu chí | Kernel Ridge Regression (KRR) | Support Vector Regression (SVR) |
|---|---|---|
| Hàm mất mát | Bình phương sai số $$L_2$$: $$\frac{1}{2}(y-\hat{y})^2$$ | Vùng không nhạy $$\epsilon$$ ($$\epsilon$$-insensitive loss): $$\max(0,\lvert y-\hat{y}\rvert-\epsilon)$$ |
| Tính chất nghiệm đối ngẫu $$\alpha$$ | Dày đặc (Dense): Hầu như mọi $$\alpha_i\neq 0$$ | Thưa (Sparse): Chỉ các điểm nằm ngoài vùng lề $$\epsilon$$ mới có $$\alpha_i\neq 0$$ |
| Cơ chế tối ưu | Nghiệm đóng đại số tuyến tính (Nghịch đảo ma trận $$O(N^3)$$) | Quy hoạch toàn phương lồi (QP / SMO) |
| Tốc độ suy luận (Test Time) | Phụ thuộc toàn bộ $$N$$ mẫu huấn luyện: $$O(Nd)$$ | Chỉ phụ thuộc vào số lượng Support Vectors: $$O(N_{\mathrm{SV}}d)\ll O(Nd)$$ |