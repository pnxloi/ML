# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu dữ liệu trong tập huấn luyện | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng trong không gian đầu vào gốc | Vô hướng | $$\mathbb{N}^*$$ |
| $$D$$ | Số chiều không gian đặc trưng Hilbert sau ánh xạ phi tuyến $$\phi(\cdot)$$ | Vô hướng | $$D \in \mathbb{N}^* \cup \{\infty\}$$ |
| $$X$$ | Ma trận dữ liệu quan sát đầu vào (Design Matrix) | $$(N \times d)$$ | $$\mathbb{R}^{N \times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu thứ $$i$$ (dạng cột $$x_i \in \mathbb{R}^{d \times 1}$$) | $$(d \times 1)$$ | $$\mathbb{R}^{d \times 1}$$ |
| $$\Phi(X)$$ | Ma trận dữ liệu trong không gian Hilbert | $$(N \times D)$$ | $$\mathbb{R}^{N \times D}$$ |
| $$\phi(x_i)$$ | Vector đặc trưng sau ánh xạ phi tuyến | $$(D \times 1)$$ | $$\mathcal{H} \subseteq \mathbb{R}^{D \times 1}$$ |
| $$Y$$ | Vector nhãn mục tiêu nhị phân lưỡng cực | $$(N \times 1)$$ | $$\{-1, +1\}^N$$ |
| $$w$$ | Vector trọng số pháp tuyến của siêu phẳng phân chia | $$(D \times 1)$$ | $$\mathcal{H} \subseteq \mathbb{R}^{D \times 1}$$ |
| $$b$$ | Hệ số chệch của siêu phẳng (Bias) | $$(1 \times 1)$$ | $$\mathbb{R}$$ |
| $$\boldsymbol{\xi}$$ | Vector biến bù độ lỏng lẻo (Slack variables - Soft Margin) | $$(N \times 1)$$ | $$\mathbb{R}_{\ge 0}^{N \times 1}$$ |
| $$\boldsymbol{\alpha}$$ | Vector nhân tử Lagrange đối ngẫu (Dual variables) | $$(N \times 1)$$ | $$\mathbb{R}_{\ge 0}^{N \times 1}$$ |
| $$\boldsymbol{\beta}$$ | Vector nhân tử Lagrange ràng buộc biến bù $$\xi_i \ge 0$$ | $$(N \times 1)$$ | $$\mathbb{R}_{\ge 0}^{N \times 1}$$ |
| $$K$$ | Ma trận hạt nhân Gram (Kernel Matrix: $$K_{ij} = k(x_i, x_j)$$) | $$(N \times N)$$ | $$\mathbb{S}_{+}^{N}$$ |
| $$C$$ | Siêu tham số phạt vi phạm ràng buộc (Penalty parameter) | Vô hướng | $$\mathbb{R}^+$$ |
| $$\mathbf{1}_N$$ | Vector cột toàn phần tử $$1$$ | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$\hat{Y}$$ | Vector nhãn phân loại dự đoán | $$(N \times 1)$$ | $$\{-1, +1\}^N$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Ma trận dữ liệu gốc $$X$$ và ma trận hạt nhân Gram $$K$$:

$$X = \begin{bmatrix} x_1^T \\ x_2^T \\ \vdots \\ x_N^T \end{bmatrix} = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d} \\ x_{21} & x_{22} & \cdots & x_{2d} \\ \vdots & \vdots & \ddots & \vdots \\ x_{N1} & x_{N2} & \cdots & x_{Nd} \end{bmatrix} \in \mathbb{R}^{N \times d}, \quad K = \begin{bmatrix} k(x_1, x_1) & k(x_1, x_2) & \cdots & k(x_1, x_N) \\ k(x_2, x_1) & k(x_2, x_2) & \cdots & k(x_2, x_N) \\ \vdots & \vdots & \ddots & \vdots \\ k(x_N, x_1) & k(x_N, x_2) & \cdots & k(x_N, x_N) \end{bmatrix} \in \mathbb{S}_+^{N \times N}$$

Vector nhãn $$Y$$, vector nhân tử đối ngẫu $$\boldsymbol{\alpha}$$, và vector biến bù $$\boldsymbol{\xi}$$:

$$Y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_N \end{bmatrix} \in \{-1, +1\}^{N \times 1}, \quad \boldsymbol{\alpha} = \begin{bmatrix} \alpha_1 \\ \alpha_2 \\ \vdots \\ \alpha_N \end{bmatrix} \in \mathbb{R}_{\ge 0}^{N \times 1}, \quad \boldsymbol{\xi} = \begin{bmatrix} \xi_1 \\ \xi_2 \\ \vdots \\ \xi_N \end{bmatrix} \in \mathbb{R}_{\ge 0}^{N \times 1}$$

# 2. Quy trình tính toán (Forward Pass)

## Biểu diễn giải tích từng bước

### Dạng nguyên thủy (Primal Representation)

Với một điểm dữ liệu kiểm tra $$x \in \mathbb{R}^d$$, ánh xạ vào không gian $$\mathcal{H}$$ qua $$\phi(x)$$. Giá trị kích hoạt đại số (decision score):

$$f(x) = w^T \phi(x) + b$$

Dự đoán nhãn nhị phân:

$$\hat{y} = \mathrm{sgn}(f(x)) = \mathrm{sgn}(w^T \phi(x) + b)$$

### Dạng đối ngẫu thông qua hàm Hạt nhân (Dual Kernelized Representation)

Theo Định lý Biểu diễn (Representer Theorem), vector pháp tuyến tối ưu $$w^*$$ luôn nằm trong không gian con sinh bởi các mẫu huấn luyện:

$$w^* = \sum_{i=1}^N \alpha_i y_i \phi(x_i)$$

Thế vào hàm quyết định:

$$f(x) = \left( \sum_{i=1}^N \alpha_i y_i \phi(x_i) \right)^T \phi(x) + b = \sum_{i=1}^N \alpha_i y_i \langle \phi(x_i), \phi(x) \rangle_{\mathcal{H}} + b$$

Áp dụng Kernel Trick $$k(x_i, x) = \langle \phi(x_i), \phi(x) \rangle$$:

$$f(x) = \sum_{i \in \text{SV}} \alpha_i y_i k(x_i, x) + b$$

Trong đó $$\text{SV} = \{i \in \{1, \dots, N\} \mid \alpha_i > 0\}$$ là tập hợp các chỉ số của các Vector Hỗ trợ (Support Vectors).

## Chiếu kích thước (Dimension Tracking)

Xét ma trận hạt nhân kiểm tra $$K_{\text{test}} \in \mathbb{R}^{N_{\text{test}} \times N}$$ giữa $$N_{\text{test}}$$ mẫu mới và $$N$$ mẫu huấn luyện:

$$\begin{aligned} f(X_{\text{test}}) &= \underbrace{K_{\text{test}}}_{(N_{\text{test}} \times N)} \cdot \underbrace{\mathrm{diag}(Y)}_{(N \times N)} \cdot \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} + \underbrace{\mathbf{1}_{N_{\text{test}}} b}_{(N_{\text{test}} \times 1)} \longrightarrow (N_{\text{test}} \times 1) \\ \hat{Y}_{\text{test}} &= \mathrm{sgn}\left( \underbrace{f(X_{\text{test}})}_{(N_{\text{test}} \times 1)} \right) \xrightarrow{\text{element-wise}} (N_{\text{test}} \times 1) \end{aligned}$$

## Ý nghĩa toán học và hình học

### Lề hình học (Geometric Margin)

Khoảng cách Euclid từ điểm $$x_i$$ đến siêu phẳng $$\mathcal{H}_{w, b} = \{x \mid w^T \phi(x) + b = 0\}$$:

$$\gamma_i = \frac{y_i (w^T \phi(x_i) + b)}{\|w\|_2}$$

SVM áp đặt điều kiện chuẩn hóa lề hàm số (functional margin) đối với các điểm nằm gần siêu phẳng nhất (Support Vectors) là $$y_i (w^T \phi(x_i) + b) = 1$$. Khi đó, lề hình học của siêu phẳng là:

$$\gamma = \min_i \gamma_i = \frac{1}{\|w\|_2}$$

### Dải phân cách cực đại (Maximum Margin Slab)

Khoảng cách phân cách giữa hai siêu phẳng biên $$w^T \phi(x) + b = +1$$ và $$w^T \phi(x) + b = -1$$ là:

$$\text{Margin Width} = \frac{1 - (-1)}{\|w\|_2} = \frac{2}{\|w\|_2}$$

Cực đại hóa lề hình học $$\frac{2}{\|w\|_2}$$ tương đương với cực tiểu hóa bình phương chuẩn $$\frac{1}{2}\|w\|_2^2$$.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## 1. Bài toán Tối ưu Gốc: Hard-Margin SVM

Giả thiết tập dữ liệu phân tách tuyến tính tuyệt đối trong không gian $$\mathcal{H}$$. Ta cực đại hóa lề hình học dẫn đến bài toán quy hoạch toàn phương lồi (Convex Quadratic Program):

$$\min_{w, b} \frac{1}{2} \|w\|_2^2 \quad \text{sao cho} \quad y_i(w^T \phi(x_i) + b) \ge 1, \quad \forall i = 1, \dots, N$$

## 2. Suy dẫn Soft-Margin SVM từ Hinge Loss

Khi dữ liệu không khả phân tuyến tính (có nhiễu hoặc chồng lấn giữa các lớp), ràng buộc $$y_i(w^T \phi(x_i) + b) \ge 1$$ bị vi phạm. Ta cho phép sai số phân loại thông qua việc tối thiểu hóa hàm mất mát Hinge Loss:

$$L_{\text{hinge}}(z) = \max(0, 1 - z), \quad \text{với } z_i = y_i(w^T \phi(x_i) + b)$$

Nếu $$z_i \ge 1$$: Điểm nằm đúng phía ngoài hoặc trên siêu phẳng biên $$\implies L_{\text{hinge}} = 0$$.

Nếu $$z_i < 1$$: Điểm xâm phạm vào vùng lề hoặc bị phân loại sai $$\implies L_{\text{hinge}} = 1 - z_i > 0$$.

Hàm mục tiêu theo nguyên lý Cực tiểu hóa Rủi ro Cấu trúc (Structural Risk Minimization - SRM):

$$J(w, b) = \underbrace{\frac{1}{2} \|w\|_2^2}_{\text{Điều chuẩn } L_2 \text{ (Max Margin)}} + C \sum_{i=1}^N \max\left(0, 1 - y_i(w^T \phi(x_i) + b)\right)$$

Đặt các biến phụ trợ (Slack variables) $$\xi_i = \max\left(0, 1 - y_i(w^T \phi(x_i) + b)\right)$$. Định nghĩa này tương đương với hệ ràng buộc:

$$\xi_i \ge 0 \quad \text{và} \quad \xi_i \ge 1 - y_i(w^T \phi(x_i) + b) \iff y_i(w^T \phi(x_i) + b) \ge 1 - \xi_i$$

Ta thu được bài toán Soft-Margin SVM dạng Nguyên thủy (Primal Form):

$$\min_{w, b, \boldsymbol{\xi}} \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^N \xi_i \quad \text{sao cho} \quad \begin{cases} y_i(w^T \phi(x_i) + b) \ge 1 - \xi_i \\ \xi_i \ge 0 \end{cases} \quad \forall i = 1, \dots, N$$

## Biểu diễn dạng vector hóa ma trận

Định nghĩa ma trận đường chéo nhãn $$D_Y = \mathrm{diag}(Y) \in \mathbb{R}^{N \times N}$$ và $$\Phi = \Phi(X) \in \mathbb{R}^{N \times D}$$:

$$J(w, b, \boldsymbol{\xi}) = \frac{1}{2} w^T w + C \mathbf{1}_N^T \boldsymbol{\xi}$$

Với các ràng buộc vector:

$$D_Y (\Phi w + \mathbf{1}_N b) \ge \mathbf{1}_N - \boldsymbol{\xi}, \quad \boldsymbol{\xi} \ge \mathbf{0}_N$$

Kiểm tra kích thước vô hướng:

$$J = \frac{1}{2} \underbrace{w^T}_{(1 \times D)} \underbrace{w}_{(D \times 1)} + C \underbrace{\mathbf{1}_N^T}_{(1 \times N)} \underbrace{\boldsymbol{\xi}}_{(N \times 1)} \longrightarrow (1 \times 1)$$

# 4. Cơ chế Học & Tối ưu hóa (Primal/Dual Form, KKT Conditions & SMO)

## Thiết lập Hàm Lagrange

Gán nhân tử Lagrange $$\alpha_i \ge 0$$ cho ràng buộc lề, và $$\beta_i \ge 0$$ cho ràng buộc biến bù $$\xi_i \ge 0$$:

$$\mathcal{L}(w, b, \boldsymbol{\xi}, \boldsymbol{\alpha}, \boldsymbol{\beta}) = \frac{1}{2} w^T w + C \sum_{i=1}^N \xi_i - \sum_{i=1}^N \alpha_i \left[ y_i(w^T \phi(x_i) + b) - 1 + \xi_i \right] - \sum_{i=1}^N \beta_i \xi_i$$

## Điều kiện Karush-Kuhn-Tucker (KKT Conditions)

Vì hàm mục tiêu lồi và các ràng buộc affine, điều kiện KKT là điều kiện cần và đủ cho tính tối ưu toàn cục.

### Tính dừng vi phân (Stationarity)

$$\nabla_w \mathcal{L} = w - \sum_{i=1}^N \alpha_i y_i \phi(x_i) = \mathbf{0} \implies w = \sum_{i=1}^N \alpha_i y_i \phi(x_i) \quad (1)$$

$$\frac{\partial \mathcal{L}}{\partial b} = -\sum_{i=1}^N \alpha_i y_i = 0 \implies \sum_{i=1}^N \alpha_i y_i = 0 \quad (2)$$

$$\frac{\partial \mathcal{L}}{\partial \xi_i} = C - \alpha_i - \beta_i = 0 \implies C = \alpha_i + \beta_i \quad (3)$$

### Khả thi nguyên thủy (Primal Feasibility)

$$y_i(w^T \phi(x_i) + b) - 1 + \xi_i \ge 0, \quad \xi_i \ge 0, \quad \forall i = 1, \dots, N$$

### Khả thi đối ngẫu (Dual Feasibility)

$$\alpha_i \ge 0, \quad \beta_i \ge 0, \quad \forall i = 1, \dots, N$$

Từ $$ (3) $$, vì $$\beta_i \ge 0 \implies \alpha_i = C - \beta_i \le C$$. Kết hợp lại ta có ràng buộc hộp (Box Constraint):

$$0 \le \alpha_i \le C, \quad \forall i = 1, \dots, N$$

### Bù lỏng lẻo (Complementary Slackness)

$$\alpha_i \left[ y_i(w^T \phi(x_i) + b) - 1 + \xi_i \right] = 0 \quad (4)$$

$$\beta_i \xi_i = (C - \alpha_i) \xi_i = 0 \quad (5)$$

### Phân tích hình học các nhóm điểm từ điều kiện KKT

**Trường hợp 1 ($$\alpha_i = 0$$):** Từ $$ (5) \implies \xi_i = 0$$. Từ khả thi nguyên thủy $$\implies y_i(w^T \phi(x_i) + b) \ge 1$$. Đây là các điểm nằm ngoài lề, được phân loại chính xác hoàn hảo và không ảnh hưởng đến vị trí siêu phẳng.

**Trường hợp 2 ($$0 < \alpha_i < C$$):** Từ $$ (5) \implies \beta_i > 0 \implies \xi_i = 0$$. Từ $$ (4) \implies y_i(w^T \phi(x_i) + b) = 1$$. Đây là các Free Support Vectors nằm chính xác trên siêu phẳng lề biên. Các điểm này quyết định giá trị của hệ số chệch $$b$$.

**Trường hợp 3 ($$\alpha_i = C$$):** Từ $$ (3) \implies \beta_i = 0 \implies \xi_i \ge 0$$. Từ $$ (4) \implies y_i(w^T \phi(x_i) + b) = 1 - \xi_i$$. Đây là các Bounded Support Vectors nằm trong vùng lề ($$0 < \xi_i \le 1$$) hoặc bị phân loại sai ($$\xi_i > 1$$).

## Suy dẫn Bài toán Đối ngẫu Wolfe (Wolfe Dual Problem)

Thay $$ (1) $$, $$ (2) $$, $$ (3) $$ vào hàm Lagrange $$\mathcal{L}$$:

$$\begin{aligned} \mathcal{L}_{\text{dual}} &= \frac{1}{2} \left( \sum_{i=1}^N \alpha_i y_i \phi(x_i) \right)^T \left( \sum_{j=1}^N \alpha_j y_j \phi(x_j) \right) - \sum_{i=1}^N \alpha_i y_i \phi(x_i)^T \left( \sum_{j=1}^N \alpha_j y_j \phi(x_j) \right) \\ &\quad - b \underbrace{\sum_{i=1}^N \alpha_i y_i}_{= 0} + \sum_{i=1}^N \alpha_i + \sum_{i=1}^N \underbrace{(C - \alpha_i - \beta_i)}_{= 0} \xi_i \\ &= \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j \langle \phi(x_i), \phi(x_j) \rangle \end{aligned}$$

Thay $$\langle \phi(x_i), \phi(x_j) \rangle = K_{ij}$$, thu được bài toán Quy hoạch Toàn phương Đối ngẫu (Dual QP):

$$\max_{\boldsymbol{\alpha}} \left[ \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K_{ij} \right]$$

Chuyển về bài toán cực tiểu hóa chuẩn:

$$\min_{\boldsymbol{\alpha}} \left[ \frac{1}{2} \boldsymbol{\alpha}^T \left( (Y Y^T) \odot K \right) \boldsymbol{\alpha} - \mathbf{1}_N^T \boldsymbol{\alpha} \right] \quad \text{sao cho} \quad \begin{cases} \mathbf{1}_N^T (\boldsymbol{\alpha} \odot Y) = 0 \\ 0 \le \alpha_i \le C, \quad \forall i = 1, \dots, N \end{cases}$$

### Kiểm tra kích thước ma trận lõi

$$G = (Y Y^T) \odot K = \underbrace{(Y Y^T)}_{(N \times N)} \odot \underbrace{K}_{(N \times N)} \in \mathbb{S}_+^{N \times N}$$

Hàm mục tiêu vô hướng:

$$\frac{1}{2} \underbrace{\boldsymbol{\alpha}^T}_{(1 \times N)} \underbrace{G}_{(N \times N)} \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} - \underbrace{\mathbf{1}_N^T}_{(1 \times N)} \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} \longrightarrow (1 \times 1)$$

## Xác định Hệ số Chệch $$b$$

Với bất kỳ Free Support Vector $$x_k$$ thỏa mãn $$0 < \alpha_k < C$$, ta có $$y_k(w^T \phi(x_k) + b) = 1$$. Nhân hai vế với $$y_k$$ (do $$y_k^2 = 1$$):

$$b^* = y_k - w^T \phi(x_k) = y_k - \sum_{i \in \text{SV}} \alpha_i y_i K_{ik}$$

Để ổn định sai số số học, lấy giá trị trung bình trên toàn bộ tập $$\mathcal{S}_{\text{free}} = \{k \mid 0 < \alpha_k < C\}$$:

$$b^* = \frac{1}{|\mathcal{S}_{\text{free}}|} \sum_{k \in \mathcal{S}_{\text{free}}} \left( y_k - \sum_{i \in \text{SV}} \alpha_i y_i K_{ik} \right)$$

## Thuật toán Tối ưu Tối thiểu Tuần tự (Sequential Minimal Optimization - SMO)

Do ràng buộc bình đẳng $$\sum_{i=1}^N \alpha_i y_i = 0$$, không thể tối ưu hóa từng biến đơn lẻ $$\alpha_i$$ mà phải tối ưu tối thiểu một cặp $$ (\alpha_1, \alpha_2) $$ tại mỗi bước lặp, cố định toàn bộ các $$\alpha_i$$ còn lại ($$i = 3, \dots, N$$):

$$\alpha_1 y_1 + \alpha_2 y_2 = -\sum_{i=3}^N \alpha_i y_i = \zeta \implies \alpha_1 = y_1(\zeta - \alpha_2 y_2)$$

Hàm mục tiêu đối ngẫu hai biến quy về bài toán parabol một biến bậc hai theo $$\alpha_2$$:

$$\alpha_2^{\text{new, unclipped}} = \alpha_2^{\text{old}} + \frac{y_2 (E_1 - E_2)}{\eta}$$

Trong đó:

- Sai số dự đoán: $$E_i = f(x_i) - y_i$$.
- Độ cong bậc hai: $$\eta = 2 K_{12} - K_{11} - K_{22} = -\|\phi(x_1) - \phi(x_2)\|_2^2 \le 0$$.

Cắt giá trị $$\alpha_2$$ theo ràng buộc hộp $$[L, H]$$ (Clipping):

- Nếu $$y_1 \neq y_2$$: $$L = \max(0, \alpha_2^{\text{old}} - \alpha_1^{\text{old}})$$, $$H = \min(C, C + \alpha_2^{\text{old}} - \alpha_1^{\text{old}})$$.
- Nếu $$y_1 = y_2$$: $$L = \max(0, \alpha_1^{\text{old}} + \alpha_2^{\text{old}} - C)$$, $$H = \min(C, \alpha_1^{\text{old}} + \alpha_2^{\text{old}})$$.

$$\alpha_2^{\text{new}} = \min\left(H, \max\left(L, \alpha_2^{\text{new, unclipped}}\right)\right)$$

Cập nhật biến còn lại:

$$\alpha_1^{\text{new}} = \alpha_1^{\text{old}} + y_1 y_2 (\alpha_2^{\text{old}} - \alpha_2^{\text{new}})$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Bản chất Đại số của Kernel Trick & Định lý Mercer

Hạt nhân $$k(x, z)$$ cho phép tính toán tích vô hướng trong không gian Hilbert $$\mathcal{H}$$ có số chiều cực lớn (hoặc vô hạn) mà không bao giờ cần tính toán tường minh tọa độ vector $$\phi(x)$$.

Định lý Mercer: Hàm $$k: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$$ tương đương với một tích vô hướng trong không gian Hilbert $$\mathcal{H}$$ khi và chỉ khi với mọi tập dữ liệu hữu hạn $$\{x_1, \dots, x_N\}$$, ma trận Gram tương ứng $$K \in \mathbb{R}^{N \times N}$$ ($$K_{ij} = k(x_i, x_j)$$) là ma trận đối xứng xác định bán dương:

$$c^T K c \ge 0, \quad \forall c \in \mathbb{R}^N \iff \sum_{i=1}^N \sum_{j=1}^N c_i c_j k(x_i, x_j) \ge 0$$

## Không gian Hilbert Chiều Vô hạn của Radial Basis Function (RBF / Gaussian Kernel)

Hàm nhân RBF:

$$k(x, z) = \exp\left( -\gamma \|x - z\|_2^2 \right) = \exp\left( -\gamma \|x\|_2^2 \right) \exp\left( -\gamma \|z\|_2^2 \right) \exp\left( 2\gamma x^T z \right)$$

Khai triển chuỗi Taylor cho thành phần tương tác chéo $$\exp(2\gamma x^T z)$$ với $$x, z \in \mathbb{R}$$ (trường hợp $$1$$ chiều):

$$\exp(2\gamma x z) = \sum_{n=0}^\infty \frac{(2\gamma)^n}{n!} (xz)^n = \sum_{n=0}^\infty \left( \sqrt{\frac{(2\gamma)^n}{n!}} x^n \right) \left( \sqrt{\frac{(2\gamma)^n}{n!}} z^n \right)$$

Suy ra ánh xạ đặc trưng vô hạn chiều $$\phi(x) \in \ell^2$$:

$$\phi(x) = \exp(-\gamma x^2) \begin{bmatrix} 1, & \sqrt{\frac{2\gamma}{1!}} x, & \sqrt{\frac{(2\gamma)^2}{2!}} x^2, & \cdots, & \sqrt{\frac{(2\gamma)^n}{n!}} x^n, & \cdots \end{bmatrix}^T$$

Hệ quả đại số: Không gian đặc trưng của RBF Kernel có số chiều vô hạn ($$D = \infty$$). Trong không gian này, bất kỳ tập dữ liệu hữu hạn $$N$$ điểm nào không trùng lặp đều có thể được phân tách tuyến tính hoàn hảo. Ma trận Gram của RBF Kernel luôn có các phần tử đường chéo $$K_{ii} = \exp(0) = 1$$, và là ma trận xác định dương nghiêm ngặt ($$K \succ 0$$) khi các mẫu phân biệt.

## Cơ chế Tạo Tính Thưa (Sparsity Mechanism)

Khác với Logistic Regression có vector trọng số phụ thuộc vào toàn bộ $$N$$ điểm dữ liệu:

$$w_{\text{LR}} \propto \sum_{i=1}^N (\hat{y}_i - y_i) x_i$$

Vector nghiệm của SVM có tính chất thưa vượt trội:

$$w^* = \sum_{i \in \text{SV}} \alpha_i y_i \phi(x_i)$$

Phần lớn các mẫu quan sát nằm xa siêu phẳng lề biên có nhân tử đối ngẫu $$\alpha_i = 0$$.

Ý nghĩa nén dữ liệu: Mô hình SVM nén toàn bộ thông tin của tập dữ liệu phân bố vào một tập con cục bộ gồm các điểm tựa (Support Vectors). Việc loại bỏ hoặc di chuyển bất kỳ điểm nào có $$\alpha_i = 0$$ hoàn toàn không làm thay đổi vị trí của siêu phẳng quyết định.

## Đánh đổi Bias-Variance qua Siêu tham số $$C$$ và $$\gamma$$

### Siêu tham số $$C$$ (Penalty weight)

Khi $$C \to \infty$$: Mô hình tiến về Hard-Margin SVM. Nghiêm cấm mọi vi phạm lề ($$\xi_i \to 0$$). Lề siêu phẳng co hẹp ($$\|w\|_2$$ lớn) $$\implies$$ Low Bias, High Variance (dễ Overfitting khi có nhiễu).

Khi $$C \to 0$$: Mô hình ưu tiên tối đa hóa độ rộng lề $$\frac{2}{\|w\|_2}$$, chấp nhận nhiều điểm vi phạm và phân loại sai $$\implies$$ High Bias, Low Variance (Underfitting).

### Siêu tham số $$\gamma$$ trong RBF Kernel ($$k(x, z) = e^{-\gamma \|x - z\|^2}$$)

$$\gamma$$ tỉ lệ nghịch với phương sai vùng ảnh hưởng của Gaussian $$\gamma = \frac{1}{2\sigma^2}$$.

Khi $$\gamma \to \infty$$: Bán kính ảnh hưởng tiến về $$0$$. Ma trận Gram hội tụ về ma trận đơn vị $$K \to I_N$$. Mỗi điểm dữ liệu trở thành một ốc đảo phân loại riêng biệt $$\implies$$ High Variance (Overfitting cục bộ nghiêm trọng).

Khi $$\gamma \to 0$$: Bán kính ảnh hưởng vô hạn. Hàm hạt nhân tiến về hằng số phẳng $$k(x, z) \to 1$$. Mô hình mất hoàn toàn khả năng phân tách phi tuyến $$\implies$$ High Bias (mô hình suy biến thành đường thẳng).