# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát trong tập huấn luyện | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng trong không gian gốc | Vô hướng | $$\mathbb{N}^*$$ |
| $$D$$ | Số chiều không gian Hilbert tái tạo (RKHS $$\mathcal{H}$$) | Vô hướng | $$D\in\mathbb{N}^*\cup\{\infty\}$$ |
| $$X$$ | Ma trận dữ liệu quan sát đầu vào (Design Matrix) | $$(N\times d)$$ | $$\mathbb{R}^{N\times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu thứ $$i$$ | $$(d\times 1)$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$\Phi(X)$$ | Ma trận dữ liệu sau ánh xạ vào không gian $$\mathcal{H}$$ | $$(N\times D)$$ | $$\mathbb{R}^{N\times D}$$ |
| $$\phi(x_i)$$ | Vector đặc trưng của $$x_i$$ trong không gian $$\mathcal{H}$$ | $$(D\times 1)$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$Y$$ | Vector biến mục tiêu thực tế (nhãn liên tục) | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$w$$ | Vector trọng số mô hình trong không gian $$\mathcal{H}$$ | $$(D\times 1)$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$b$$ | Hệ số chệch (Bias) | $$(1\times 1)$$ | $$\mathbb{R}$$ |
| $$\epsilon$$ | Bán kính dải không nhạy (Tube radius) | Vô hướng | $$\mathbb{R}^+$$ |
| $$C$$ | Siêu tham số điều chuẩn phạt vi phạm dải $$\epsilon$$ | Vô hướng | $$\mathbb{R}^+$$ |
| $$\xi$$ | Vector biến bù sai số vượt biên trên dải $$\epsilon$$ | $$(N\times 1)$$ | $$\mathbb{R}_{\geq 0}^{N\times 1}$$ |
| $$\xi^*$$ | Vector biến bù sai số vượt biên dưới dải $$\epsilon$$ | $$(N\times 1)$$ | $$\mathbb{R}_{\geq 0}^{N\times 1}$$ |
| $$\alpha$$ | Vector nhân tử Lagrange cho ràng buộc biên trên | $$(N\times 1)$$ | $$[0,C]^N$$ |
| $$\alpha^*$$ | Vector nhân tử Lagrange cho ràng buộc biên dưới | $$(N\times 1)$$ | $$[0,C]^N$$ |
| $$K$$ | Ma trận hạt nhân Gram ($$K_{ij}=k(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle$$) | $$(N\times N)$$ | $$\mathbb{S}_+^N$$ |
| $$\mathbf{1}_N$$ | Vector cột toàn phần tử 1 | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$\hat{Y}$$ | Vector giá trị hàm hồi quy dự đoán | $$(N\times 1)$$ | $$\mathbb{R}^{N\times 1}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

### Ma trận dữ liệu đầu vào $$X$$ và ma trận chiếu không gian đặc trưng $$\Phi(X)$$

$$X=\begin{bmatrix}x_1^T\\x_2^T\\\vdots\\x_N^T\end{bmatrix}=\begin{bmatrix}x_{11}&x_{12}&\cdots&x_{1d}\\x_{21}&x_{22}&\cdots&x_{2d}\\\vdots&\vdots&\ddots&\vdots\\x_{N1}&x_{N2}&\cdots&x_{Nd}\end{bmatrix}\in\mathbb{R}^{N\times d},\quad\Phi(X)=\begin{bmatrix}\phi(x_1)^T\\\phi(x_2)^T\\\vdots\\\phi(x_N)^T\end{bmatrix}\in\mathbb{R}^{N\times D}$$

### Vector nhãn $$Y$$, các vector biến bù $$\xi,\xi^*$$, và các vector nhân tử Lagrange $$\alpha,\alpha^*$$

$$Y=\begin{bmatrix}y_1\\y_2\\\vdots\\y_N\end{bmatrix}\in\mathbb{R}^{N\times 1},\quad\xi=\begin{bmatrix}\xi_1\\\xi_2\\\vdots\\\xi_N\end{bmatrix}\in\mathbb{R}_{\geq 0}^{N\times 1},\quad\xi^*=\begin{bmatrix}\xi_1^*\\\xi_2^*\\\vdots\\\xi_N^*\end{bmatrix}\in\mathbb{R}_{\geq 0}^{N\times 1}$$

$$\alpha=\begin{bmatrix}\alpha_1\\\alpha_2\\\vdots\\\alpha_N\end{bmatrix}\in[0,C]^{N\times 1},\quad\alpha^*=\begin{bmatrix}\alpha_1^*\\\alpha_2^*\\\vdots\\\alpha_N^*\end{bmatrix}\in[0,C]^{N\times 1}$$

### Ma trận hạt nhân Gram $$K\in\mathbb{S}_+^{N\times N}$$

$$K=\begin{bmatrix}k(x_1,x_1)&k(x_1,x_2)&\cdots&k(x_1,x_N)\\k(x_2,x_1)&k(x_2,x_2)&\cdots&k(x_2,x_N)\\\vdots&\vdots&\ddots&\vdots\\k(x_N,x_1)&k(x_N,x_2)&\cdots&k(x_N,x_N)\end{bmatrix}=\Phi(X)\Phi(X)^T$$

# 2. Quy trình tính toán (Forward Pass)

## Biểu diễn giải tích từng bước

### Dạng nguyên thủy (Primal Representation)

Hàm ước lượng hồi quy cho một điểm kiểm tra $$x\in\mathbb{R}^{d\times 1}$$ sau khi ánh xạ qua $$\phi(x)\in\mathcal{H}$$:

$$f(x)=\langle w,\phi(x)\rangle_{\mathcal{H}}+b=w^T\phi(x)+b$$

### Dạng đối ngẫu thông qua hàm Hạt nhân (Dual Kernelized Representation)

Theo Định lý Biểu diễn (Representer Theorem), vector trọng số tối ưu $$w^*$$ được phân rã thành tổ hợp tuyến tính của các vector mẫu huấn luyện:

$$w^*=\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\phi(x_i)=\Phi(X)^T(\alpha-\alpha^*)$$

Thay thế $$w^*$$ vào phương trình hàm hồi quy:

$$\begin{aligned}f(x)&=\left(\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\phi(x_i)\right)^T\phi(x)+b\\&=\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\langle\phi(x_i),\phi(x)\rangle_{\mathcal{H}}+b\\&=\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)k(x_i,x)+b\end{aligned}$$

**Định nghĩa tập hợp các Vector Hỗ trợ hồi quy:**

$$SV=\{i\in\{1,\ldots,N\}\mid\alpha_i\neq 0\lor\alpha_i^*\neq 0\}$$

**Công thức suy luận thực tế:**

$$f(x)=\sum_{i\in SV}(\alpha_i-\alpha_i^*)k(x_i,x)+b$$

## Chiếu kích thước (Dimension Tracking)

Tính toán giá trị dự đoán trên toàn bộ tập dữ liệu huấn luyện $$\hat{Y}\in\mathbb{R}^{N\times 1}$$:

$$\hat{Y}=f(X)=\underbrace{K}_{(N\times N)}\cdot\underbrace{(\alpha-\alpha^*)}_{(N\times 1)}+\underbrace{b\mathbf{1}_N}_{(N\times 1)}\longrightarrow(N\times 1)$$

Xét một tập kiểm tra gồm $$N_*$$ mẫu quan sát $$X_*\in\mathbb{R}^{N_*\times d}$$ với ma trận hạt nhân chéo $$K_*=\Phi(X_*)\Phi(X)^T\in\mathbb{R}^{N_*\times N}$$:

$$\hat{Y}_*=f(X_*)=\underbrace{K_*}_{(N_*\times N)}\cdot\underbrace{(\alpha-\alpha^*)}_{(N\times 1)}+\underbrace{b\mathbf{1}_{N_*}}_{(N_*\times 1)}\longrightarrow(N_*\times 1)$$

## Ý nghĩa toán học và hình học của Dải $$\epsilon$$ ($$\epsilon$$-tube)

**Vùng không nhạy $$\epsilon$$ ($$\epsilon$$-insensitive Tube):** Quanh hàm hồi quy $$f(x)$$, thiết lập một dải hình trụ vô hạn (hyper-tube) có bán kính dọc theo trục tung bằng $$\epsilon$$:

$$T_\epsilon=\{(x,y)\in\mathbb{R}^d\times\mathbb{R}\mid|y-f(x)|\leq\epsilon\}\iff f(x)-\epsilon\leq y\leq f(x)+\epsilon$$

**Biên trên và Biên dưới:** Dải được giới hạn bởi hai siêu mặt đồng dạng dịch chuyển song song:

Biên trên:

$$\bar{f}(x)=f(x)+\epsilon$$

Biên dưới:

$$\underline{f}(x)=f(x)-\epsilon$$

**Ý nghĩa hình học của biến bù $$\xi_i,\xi_i^*$$:**

Nếu điểm $$ (x_i,y_i)$$ nằm trọn bên trong hoặc trên thành ống $$T_\epsilon$$: Sai số được bỏ qua hoàn toàn ($$\xi_i=0,\xi_i^*=0$$).

Nếu điểm $$ (x_i,y_i)$$ vượt quá thành ống phía trên ($$y_i>f(x_i)+\epsilon$$): Khoảng cách vượt biên được đo bởi $$\xi_i=y_i-(f(x_i)+\epsilon)>0$$, trong khi $$\xi_i^*=0$$.

Nếu điểm $$ (x_i,y_i)$$ rơi xuống dưới thành ống ($$y_i<f(x_i)-\epsilon$$): Khoảng cách vượt biên dưới được đo bởi $$\xi_i^*=(f(x_i)-\epsilon)-y_i>0$$, trong khi $$\xi_i=0$$.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Suy dẫn từ Hàm Mất mát Không nhạy $$\epsilon$$ (Vapnik's $$\epsilon$$-insensitive Loss)

Hàm mất mát $$L_\epsilon:\mathbb{R}\to\mathbb{R}_{\geq 0}$$ do Vapnik đề xuất được định nghĩa:

$$L_\epsilon(y,f(x))=|y-f(x)|_\epsilon=\max(0,|y-f(x)|-\epsilon)=\begin{cases}0&\text{nếu }|y-f(x)|\leq\epsilon\\|y-f(x)|-\epsilon&\text{nếu }|y-f(x)|>\epsilon\end{cases}$$

### Nguồn gốc Thống kê (Maximum Likelihood Estimation under $$\epsilon$$-contaminated Noise)

Xét mô hình hồi quy $$y=f(x)+\delta$$, trong đó nhiễu $$\delta$$ tuân theo phân phối tiệm cận Laplace với vùng chết (dead zone):

$$p(\delta)=\frac{1}{2(1+\epsilon)}\exp(-|\delta|_\epsilon)$$

Hàm log-likelihood âm chuẩn hóa tương ứng trực tiếp với việc cực tiểu hóa hàm mất mát $$|y-f(x)|_\epsilon$$.

Theo nguyên lý Cực tiểu hóa Rủi ro Cấu trúc (Structural Risk Minimization - SRM), hàm mục tiêu cân bằng giữa độ phẳng của hàm (được đo bởi $$\|w\|_2^2$$) và tổng sai số vi phạm dải $$\epsilon$$:

$$J(w,b)=\frac{1}{2}\|w\|_2^2+C\sum_{i=1}^{N}L_\epsilon(y_i,f(x_i))$$

Với $$C>0$$ là trọng số đánh đổi giữa độ trơn và độ khớp dữ liệu.

## Chuyển đổi sang Bài toán Quy hoạch Toàn phương Lồi (Primal QP Formulation)

Do hàm $$L_\epsilon$$ có điểm gãy không khả vi tại $$|y-f(x)|=\epsilon$$, ta đưa vào hai biến bù độ lỏng lẻo không âm $$\xi_i,\xi_i^*\geq 0$$ cho mỗi mẫu $$i$$:

$$L_\epsilon(y_i,f(x_i))=\xi_i+\xi_i^*$$

Với các ràng buộc tuyến tính áp đặt cho từng phía của dải:

$$\begin{cases}y_i-(w^T\phi(x_i)+b)\leq\epsilon+\xi_i\\(w^T\phi(x_i)+b)-y_i\leq\epsilon+\xi_i^*\\\xi_i\geq 0,\quad\xi_i^*\geq 0\end{cases}\quad\forall i=1,\ldots,N$$

Ta thu được bài toán SVR dạng Nguyên thủy (Primal Form):

$$\min_{w,b,\xi,\xi^*}\frac{1}{2}\|w\|_2^2+C\sum_{i=1}^{N}(\xi_i+\xi_i^*)$$

### 1. Dạng tổng đại số

$$\min_{w,b,\xi,\xi^*}\frac{1}{2}w^Tw+C\sum_{i=1}^{N}\xi_i+C\sum_{i=1}^{N}\xi_i^*$$

Thỏa mãn:

$$\begin{cases}y_i-w^T\phi(x_i)-b\leq\epsilon+\xi_i,&i=1,\ldots,N\\w^T\phi(x_i)+b-y_i\leq\epsilon+\xi_i^*,&i=1,\ldots,N\\\xi_i\geq 0,\quad\xi_i^*\geq 0,&i=1,\ldots,N\end{cases}$$

### 2. Dạng vector hóa ma trận

Định nghĩa $$\Phi=\Phi(X)\in\mathbb{R}^{N\times D}$$:

$$J(w,b,\xi,\xi^*)=\frac{1}{2}w^Tw+C\mathbf{1}_N^T\xi+C\mathbf{1}_N^T\xi^*$$

Với hệ ràng buộc ma trận:

$$\begin{cases}Y-(\Phi w+\mathbf{1}_Nb)\leq\epsilon\mathbf{1}_N+\xi\\(\Phi w+\mathbf{1}_Nb)-Y\leq\epsilon\mathbf{1}_N+\xi^*\\\xi\geq 0_N,\quad\xi^*\geq 0_N\end{cases}$$

**Kiểm tra kích thước vô hướng:**

$$J=\underbrace{\frac{1}{2}\underbrace{w^T}_{(1\times D)}\underbrace{w}_{(D\times 1)}}_{\longrightarrow(1\times 1)}+\underbrace{C\underbrace{\mathbf{1}_N^T}_{(1\times N)}\underbrace{\xi}_{(N\times 1)}}_{\longrightarrow(1\times 1)}+\underbrace{C\underbrace{\mathbf{1}_N^T}_{(1\times N)}\underbrace{\xi^*}_{(N\times 1)}}_{\longrightarrow(1\times 1)}$$

# 4. Cơ chế Học & Tối ưu hóa (Backward Pass / Dual Derivation & KKT)

## Thiết lập Hàm Lagrange

Gán các vector nhân tử Lagrange không âm:

- $$\alpha\in\mathbb{R}_{\geq 0}^N$$ cho ràng buộc sai số vượt biên trên: $$y_i-w^T\phi(x_i)-b-\epsilon-\xi_i\leq 0$$
- $$\alpha^*\in\mathbb{R}_{\geq 0}^N$$ cho ràng buộc sai số vượt biên dưới: $$w^T\phi(x_i)+b-y_i-\epsilon-\xi_i^*\leq 0$$
- $$\eta\in\mathbb{R}_{\geq 0}^N$$ cho ràng buộc không âm $$\xi_i\geq 0\iff-\xi_i\leq 0$$
- $$\eta^*\in\mathbb{R}_{\geq 0}^N$$ cho ràng buộc không âm $$\xi_i^*\geq 0\iff-\xi_i^*\leq 0$$

**Hàm Lagrange tổng quát:**

$$\begin{aligned}L(w,b,\xi,\xi^*,\alpha,\alpha^*,\eta,\eta^*)&=\frac{1}{2}w^Tw+C\sum_{i=1}^{N}(\xi_i+\xi_i^*)\\&\quad-\sum_{i=1}^{N}\alpha_i(\epsilon+\xi_i-y_i+w^T\phi(x_i)+b)\\&\quad-\sum_{i=1}^{N}\alpha_i^*(\epsilon+\xi_i^*+y_i-w^T\phi(x_i)-b)\\&\quad-\sum_{i=1}^{N}\eta_i\xi_i-\sum_{i=1}^{N}\eta_i^*\xi_i^*\end{aligned}$$

## Điều kiện Tối ưu Karush-Kuhn-Tucker (KKT Conditions)

Vì bài toán nguyên thủy là bài toán quy hoạch toàn phương lồi với các ràng buộc affine và thỏa mãn điều kiện Slater, hệ điều kiện KKT là điều kiện cần và đủ cho tính tối ưu.

### Tính dừng vi phân (Stationarity)

$$\nabla_wL=w-\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\phi(x_i)=0\implies w=\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\phi(x_i)\tag{1}$$

$$\frac{\partial L}{\partial b}=-\sum_{i=1}^{N}\alpha_i+\sum_{i=1}^{N}\alpha_i^*=0\implies\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)=0\tag{2}$$

$$\frac{\partial L}{\partial \xi_i}=C-\alpha_i-\eta_i=0\implies C=\alpha_i+\eta_i\tag{3}$$

$$\frac{\partial L}{\partial \xi_i^*}=C-\alpha_i^*-\eta_i^*=0\implies C=\alpha_i^*+\eta_i^*\tag{4}$$

### Khả thi nguyên thủy (Primal Feasibility)

$$y_i-w^T\phi(x_i)-b\leq\epsilon+\xi_i,\quad w^T\phi(x_i)+b-y_i\leq\epsilon+\xi_i^*,\quad\xi_i\geq 0,\quad\xi_i^*\geq 0$$

### Khả thi đối ngẫu (Dual Feasibility)

$$\alpha_i\geq 0,\quad\alpha_i^*\geq 0,\quad\eta_i\geq 0,\quad\eta_i^*\geq 0$$

Từ (3) và (4), vì $$\eta_i,\eta_i^*\geq 0$$, ta suy ra ràng buộc hộp (Box Constraints):

$$0\leq\alpha_i\leq C\quad\text{và}\quad 0\leq\alpha_i^*\leq C,\quad\forall i=1,\ldots,N$$

### Bù lỏng lẻo (Complementary Slackness)

$$\alpha_i(\epsilon+\xi_i-y_i+w^T\phi(x_i)+b)=0\tag{5}$$

$$\alpha_i^*(\epsilon+\xi_i^*+y_i-w^T\phi(x_i)-b)=0\tag{6}$$

$$\eta_i\xi_i=(C-\alpha_i)\xi_i=0\tag{7}$$

$$\eta_i^*\xi_i^*=(C-\alpha_i^*)\xi_i^*=0\tag{8}$$

## Bổ đề Triệt tiêu Cặp Nhân tử Đối ngẫu

**Định lý:** Với mọi mẫu $$i\in\{1,\ldots,N\}$$ và $$\epsilon>0$$, tích của cặp nhân tử Lagrange luôn bằng $$0$$:

$$\alpha_i\cdot\alpha_i^*=0$$

**Chứng minh giải tích:** Giả sử phản chứng tồn tại chỉ số $$i$$ sao cho $$\alpha_i>0$$ và $$\alpha_i^*>0$$.

Từ (5) và (6):

$$\begin{cases}y_i-w^T\phi(x_i)-b=\epsilon+\xi_i\\w^T\phi(x_i)+b-y_i=\epsilon+\xi_i^*\end{cases}$$

Cộng hai phương trình vế theo vế:

$$0=2\epsilon+\xi_i+\xi_i^*$$

Vì $$\epsilon>0$$ và $$\xi_i\geq 0,\xi_i^*\geq 0$$, vế phải luôn thỏa mãn $$2\epsilon+\xi_i+\xi_i^*\geq 2\epsilon>0$$. Điều này dẫn đến mâu thuẫn $$0>0$$. Do đó, tại bất kỳ mẫu nào, $$\alpha_i$$ và $$\alpha_i^*$$ không thể đồng thời khác $$0$$ ($$\alpha_i\alpha_i^*=0$$).

## Suy dẫn Bài toán Đối ngẫu Wolfe (Wolfe Dual Problem)

Thế các điều kiện dừng (1), (2), (3), (4) vào hàm Lagrange:

$$\begin{aligned}L_{\mathrm{dual}}&=\frac{1}{2}w^Tw-w^T\underbrace{\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)\phi(x_i)}_{=w}-b\underbrace{\sum_{i=1}^{N}(\alpha_i-\alpha_i^*)}_{=0}\\&\quad-\epsilon\sum_{i=1}^{N}(\alpha_i+\alpha_i^*)+\sum_{i=1}^{N}y_i(\alpha_i-\alpha_i^*)\\&\quad+\sum_{i=1}^{N}\underbrace{(C-\alpha_i-\eta_i)}_{=0}\xi_i+\sum_{i=1}^{N}\underbrace{(C-\alpha_i^*-\eta_i^*)}_{=0}\xi_i^*\\&=-\frac{1}{2}\|w\|_2^2-\epsilon\sum_{i=1}^{N}(\alpha_i+\alpha_i^*)+\sum_{i=1}^{N}y_i(\alpha_i-\alpha_i^*)\end{aligned}$$

Khai triển $$\|w\|_2^2$$ theo ma trận hạt nhân $$K_{ij}=\langle\phi(x_i),\phi(x_j)\rangle$$:

$$\|w\|_2^2=\sum_{i=1}^{N}\sum_{j=1}^{N}(\alpha_i-\alpha_i^*)(\alpha_j-\alpha_j^*)K_{ij}=(\alpha-\alpha^*)^TK(\alpha-\alpha^*)$$

Ta thu được bài toán SVR Đối ngẫu Toàn phương (Dual QP):

$$\max_{\alpha,\alpha^*}\left[-\frac{1}{2}(\alpha-\alpha^*)^TK(\alpha-\alpha^*)-\epsilon\mathbf{1}_N^T(\alpha+\alpha^*)+Y^T(\alpha-\alpha^*)\right]$$

Chuyển đổi về bài toán cực tiểu hóa chính tắc:

$$\min_{\alpha,\alpha^*}\left[\frac{1}{2}(\alpha-\alpha^*)^TK(\alpha-\alpha^*)+\epsilon\mathbf{1}_N^T(\alpha+\alpha^*)-Y^T(\alpha-\alpha^*)\right]$$

Thỏa mãn các ràng buộc:

$$\mathbf{1}_N^T(\alpha-\alpha^*)=0,\quad 0_N\leq\alpha\leq C\mathbf{1}_N,\quad 0_N\leq\alpha^*\leq C\mathbf{1}_N$$

### Kiểm tra tính tương thích kích thước (Dimension Matching)

Đặt $$\beta=\alpha-\alpha^*\in\mathbb{R}^{N\times 1}$$:

$$J_{\mathrm{dual}}=\underbrace{\frac{1}{2}\underbrace{\beta^T}_{(1\times N)}\underbrace{K}_{(N\times N)}\underbrace{\beta}_{(N\times 1)}}_{\longrightarrow(1\times 1)}+\underbrace{\epsilon\underbrace{\mathbf{1}_N^T}_{(1\times N)}\underbrace{(\alpha+\alpha^*)}_{(N\times 1)}}_{\longrightarrow(1\times 1)}-\underbrace{\underbrace{Y^T}_{(1\times N)}\underbrace{\beta}_{(N\times 1)}}_{\longrightarrow(1\times 1)}$$

## Xác định Hệ số Chệch $$b$$ (Bias Closed-form Calculation)

Hệ số chệch $$b$$ được giải chính xác từ các điểm tựa tự do (Free Support Vectors).

### Nếu tồn tại mẫu $$k$$ thỏa mãn $$0<\alpha_k<C$$

Từ (7):

$$\eta_k>0\implies\xi_k=0$$

Từ (5):

$$y_k-f(x_k)=\epsilon\iff y_k-\sum_{j=1}^{N}(\alpha_j-\alpha_j^*)K_{jk}-b=\epsilon$$

Suy ra:

$$b=y_k-\sum_{j=1}^{N}(\alpha_j-\alpha_j^*)K_{jk}-\epsilon$$

### Nếu tồn tại mẫu $$m$$ thỏa mãn $$0<\alpha_m^*<C$$

Từ (8):

$$\eta_m^*>0\implies\xi_m^*=0$$

Từ (6):

$$f(x_m)-y_m=\epsilon\iff\sum_{j=1}^{N}(\alpha_j-\alpha_j^*)K_{jm}+b-y_m=\epsilon$$

Suy ra:

$$b=y_m-\sum_{j=1}^{N}(\alpha_j-\alpha_j^*)K_{jm}+\epsilon$$

Để ổn định sai số số học trong thực nghiệm, $$b^*$$ được lấy trung bình trên toàn bộ các điểm nằm trên hai biên:

$$b^*=\frac{1}{|S|+|S^*|}\left[\sum_{k\in S}\left(y_k-K_k^T(\alpha-\alpha^*)-\epsilon\right)+\sum_{m\in S^*}\left(y_m-K_m^T(\alpha-\alpha^*)+\epsilon\right)\right]$$

Với $$S=\{k\mid 0<\alpha_k<C\}$$ và $$S^*=\{m\mid 0<\alpha_m^*<C\}$$.

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Phân loại Hình thái Điểm dữ liệu qua Điều kiện Bù Lỏng lẻo

Dựa trên hệ phương trình KKT, toàn bộ $$N$$ điểm dữ liệu được phân hoạch thành 3 tập hợp rời rạc.

### Điểm nằm hoàn toàn trong Dải $$\epsilon$$ ($$|y_i-f(x_i)|<\epsilon$$)

- Vi phạm lề bằng $$0\implies\xi_i=0,\xi_i^*=0$$.
- Ràng buộc (5) và (6) có biểu thức trong ngoặc dương nghiêm ngặt: $$\epsilon-|y_i-f(x_i)|>0$$.
- Bắt buộc $$\alpha_i=0$$ và $$\alpha_i^*=0$$.

Hệ quả đại số: Các điểm này không đóng góp vào biểu thức của $$w^*$$ hay hàm dự đoán $$f(x)$$.

### Điểm tựa Tự do trên Biên dải $$\epsilon$$ (Free Support Vectors: $$|y_i-f(x_i)|=\epsilon$$)

- Nằm chính xác trên thành ống $$\implies\xi_i=0,\xi_i^*=0$$.
- Nhân tử đối ngẫu nằm nghiêm ngặt trong khoảng mở: $$0<\alpha_i<C$$ (hoặc $$0<\alpha_i^*<C$$).
- Các điểm này đóng vai trò xác định trực tiếp hệ số chệch $$b$$ và định vị vị trí dải $$\epsilon$$.

### Điểm tựa Bị chặn ngoài Dải $$\epsilon$$ (Bounded Support Vectors: $$|y_i-f(x_i)|>\epsilon$$)

- Mẫu bị lệch khỏi dải $$\implies\xi_i>0$$ (hoặc $$\xi_i^*>0$$).
- Từ (7) và (8) $$\implies\eta_i=0$$ (hoặc $$\eta_i^*=0$$).
- Bắt buộc nhân tử Lagrange chạm mức phạt cực đại: $$\alpha_i=C$$ (hoặc $$\alpha_i^*=C$$).

Các điểm này tương ứng với các quan sát có sai số lớn hoặc ngoại lai (outliers).

## Cơ chế Tạo Tính Thưa (Sparsity) & So sánh Đối ngẫu với Kernel Ridge Regression

Khác với bài toán phân loại SVM có dải phân cách rỗng ở giữa hai lớp, SVR chứa phần lớn dữ liệu bên trong dải $$\epsilon$$:

```text
y
▲               • (xi* > 0, alpha* = C)
│   ----------------------------------- f(x) + eps (Boundary: 0 < alpha < C)
│        o        •         o
│   - - - - - - - - - - - - - - - - - - f(x) (Predicted regression curve)
│        o           o        o   (Inside tube: alpha = 0, alpha* = 0)
│   ----------------------------------- f(x) - eps (Boundary: 0 < alpha* < C)
│             • (xi > 0, alpha = C)
└────────────────────────────────────────► x
```

**Tính thưa của SVR:** Do phần lớn dữ liệu thực tế rơi vào bên trong dải $$|y_i-f(x_i)|\leq\epsilon$$, vector $$\beta=\alpha-\alpha^*$$ có rất nhiều phần tử bằng $$0$$. Quá trình suy luận chỉ cần tính toán tích vô hướng hạt nhân trên tập mẫu thưa $$SV$$, giảm thiểu bộ nhớ và chi phí tính toán khi kiểm tra.

### So sánh với Kernel Ridge Regression (KRR)

KRR sử dụng hàm mất mát bình phương sai số $$L_2$$:

$$L(y,f(x))=(y-f(x))^2$$

Mọi sai số dù nhỏ đến đâu cũng tạo ra gradient khác $$0$$. Do đó, vector nghiệm $$\alpha_{\mathrm{KRR}}=(K+\lambda I)^{-1}Y$$ hoàn toàn dày đặc (dense); mọi mẫu dữ liệu đều là Support Vector.

SVR đánh đổi nghiệm đóng giải tích (inversion $$O(N^3)$$) để lấy tính thưa thông qua giải bài toán quy hoạch toàn phương lồi (QP), tạo khả năng nén mô hình hiệu quả.

## Tính Bền vững với Điểm Ngoại lai (Robustness Analysis via Influence Function)

Trong hồi quy bình phương tối thiểu (OLS/KRR), đạo hàm của hàm mất mát theo phần dư $$e=y-f(x)$$ tăng tuyến tính:

$$\frac{\partial L}{\partial e}=2e$$

Khi gặp điểm ngoại lai ($$|e|\to\infty$$), gradient bùng nổ vô hạn, kéo lệch toàn bộ đường hồi quy về phía điểm ngoại lai.

Trong SVR, đạo hàm của hàm mất mát $$L_\epsilon$$ theo phần dư $$e$$:

$$\frac{\partial L_\epsilon}{\partial e}=\begin{cases}+1&\text{nếu }e>\epsilon\\0&\text{nếu }|e|\leq\epsilon\\-1&\text{nếu }e<-\epsilon\end{cases}$$

**Hàm ảnh hưởng bị chặn (Bounded Influence Function):** Lực kéo (gradient) của một điểm dữ liệu lên mô hình bị bão hòa ở mức hằng số $$\pm C$$, bất kể điểm đó nằm xa dải $$\epsilon$$ đến mức nào. Do đó, SVR có tính kháng nhiễu và độ bền vững (robustness) tương tự như hồi quy trung vị (Median Regression / $$L_1$$ Loss), nhưng vượt trội hơn nhờ vùng chết $$\epsilon$$ loại bỏ dao động của các nhiễu nhỏ.

## Tương tác và Đánh đổi giữa các Siêu tham số ($$C,\epsilon,\gamma$$)

### Bán kính dải $$\epsilon$$

- Khi $$\epsilon$$ tăng: Dải mở rộng, bao trọn nhiều điểm dữ liệu hơn $$\implies$$ số lượng Support Vectors giảm ($$\|\alpha\|_0$$ giảm), mô hình trở nên thưa hơn nhưng làm tăng độ chệch (Bias tăng, Variance giảm).
- Khi $$\epsilon\to 0$$: Dải co thành một đường chỉ, mọi điểm vi phạm lề $$\implies$$ số lượng SV tiến tới $$N$$, hàm mất mát tiệm cận hàm mất mát $$L_1$$ thuần túy.

### Hệ số phạt $$C$$

- Khi $$C\to\infty$$: Phạt nặng mọi điểm nằm ngoài dải $$\implies$$ ép dải $$\epsilon$$ phải uốn lượn để bọc lấy dữ liệu, chuẩn $$\|w\|_2^2$$ tăng $$\implies$$ mô hình phức tạp, dễ quá khớp (Overfitting).
- Khi $$C\to 0$$: Ưu tiên tối đa độ phẳng của hàm ($$\|w\|_2^2\to 0$$), chấp nhận nhiều điểm rơi ra ngoài dải $$\implies$$ mô hình tiệm cận một đường nằm ngang phẳng tuyệt đối, dẫn đến dưới khớp (Underfitting).

### Độ rộng RBF Kernel $$\gamma$$

$$\gamma$$ kiểm soát độ cong địa phương của hàm cơ sở. Sự kết hợp giữa $$\gamma$$ lớn và $$C$$ lớn sẽ khiến dải $$\epsilon$$ tạo thành các ống cục bộ bao quanh từng điểm dữ liệu riêng lẻ, triệt tiêu khả năng tổng quát hóa trên dữ liệu chưa quan sát.