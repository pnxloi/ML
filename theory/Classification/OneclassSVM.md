# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát không gán nhãn trong tập huấn luyện | Vô hướng | $$N\in\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng trong không gian đầu vào gốc | Vô hướng | $$d\in\mathbb{N}^*$$ |
| $$D$$ | Số chiều không gian Hilbert tái tạo (RKHS $$\mathcal{H}$$) | Vô hướng | $$D\in\mathbb{N}^*\cup\{\infty\}$$ |
| $$X$$ | Ma trận dữ liệu quan sát đầu vào (Design Matrix) | $$N\times d$$ | $$\mathbb{R}^{N\times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu thứ $$i$$ (dạng cột $$x_i\in\mathbb{R}^{d\times 1}$$) | $$d\times 1$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$\Phi(X)$$ | Ma trận dữ liệu sau ánh xạ vào không gian $$\mathcal{H}$$ | $$N\times D$$ | $$\mathbb{R}^{N\times D}$$ |
| $$\phi(x_i)$$ | Vector đặc trưng sau ánh xạ vào $$\mathcal{H}$$ | $$D\times 1$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$w$$ | Vector pháp tuyến của siêu phẳng phân tách khỏi gốc tọa độ | $$D\times 1$$ | $$\mathcal{H}\subseteq\mathbb{R}^{D\times 1}$$ |
| $$\rho$$ | Khoảng cách đại số từ gốc tọa độ đến siêu phẳng (Offset) | $$1\times 1$$ | $$\mathbb{R}$$ |
| $$\nu$$ | Siêu tham số chặn trên tỷ lệ ngoại lai và chặn dưới tỷ lệ Support Vectors | Vô hướng | $$(0,1)$$ |
| $$\xi$$ | Vector biến bù độ lỏng lẻo (Slack variables) | $$N\times 1$$ | $$\mathbb{R}_{\geq 0}^{N\times 1}$$ |
| $$\alpha$$ | Vector nhân tử Lagrange đối ngẫu | $$N\times 1$$ | $$[0,\frac{1}{\nu N}]^N$$ |
| $$\beta$$ | Vector nhân tử Lagrange cho ràng buộc không âm $$\xi_i\geq 0$$ | $$N\times 1$$ | $$\mathbb{R}_{\geq 0}^{N\times 1}$$ |
| $$K$$ | Ma trận hạt nhân Gram, với $$K_{ij}=k(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle$$ | $$N\times N$$ | $$\mathbb{S}_+^N$$ |
| $$\mathbf{1}_N$$ | Vector cột toàn phần tử 1 | $$N\times 1$$ | $$\mathbb{R}^{N\times 1}$$ |
| $$\hat{y}$$ | Nhãn phân loại dự đoán (+1: Chuẩn / Inlier, −1: Bất thường / Outlier) | Vô hướng | $$\{-1,+1\}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

### Ma trận dữ liệu đầu vào $$X$$ và ma trận chiếu vào không gian Hilbert $$\Phi(X)$$

$$X=\begin{bmatrix}x_1^T\\x_2^T\\\vdots\\x_N^T\end{bmatrix}=\begin{bmatrix}x_{11}&x_{12}&\cdots&x_{1d}\\x_{21}&x_{22}&\cdots&x_{2d}\\\vdots&\vdots&\ddots&\vdots\\x_{N1}&x_{N2}&\cdots&x_{Nd}\end{bmatrix}\in\mathbb{R}^{N\times d}$$

$$\Phi(X)=\begin{bmatrix}\phi(x_1)^T\\\phi(x_2)^T\\\vdots\\\phi(x_N)^T\end{bmatrix}\in\mathbb{R}^{N\times D}$$

### Vector biến bù $$\xi$$, vector nhân tử Lagrange $$\alpha$$, và vector pháp tuyến $$w$$

$$\xi=\begin{bmatrix}\xi_1\\\xi_2\\\vdots\\\xi_N\end{bmatrix}\in\mathbb{R}_{\geq 0}^{N\times 1},\qquad\alpha=\begin{bmatrix}\alpha_1\\\alpha_2\\\vdots\\\alpha_N\end{bmatrix}\in\left[0,\frac{1}{\nu N}\right]^{N\times 1},\qquad w=\begin{bmatrix}w_1\\w_2\\\vdots\\w_D\end{bmatrix}\in\mathcal{H}$$

### Ma trận hạt nhân Gram $$K\in\mathbb{S}_+^{N\times N}$$

$$K=\begin{bmatrix}k(x_1,x_1)&k(x_1,x_2)&\cdots&k(x_1,x_N)\\k(x_2,x_1)&k(x_2,x_2)&\cdots&k(x_2,x_N)\\\vdots&\vdots&\ddots&\vdots\\k(x_N,x_1)&k(x_N,x_2)&\cdots&k(x_N,x_N)\end{bmatrix}=\Phi(X)\Phi(X)^T$$

# 2. Quy trình tính toán (Forward Pass)

## Biểu diễn giải tích từng bước

### Dạng nguyên thủy (Primal Representation)

Với một vector mẫu kiểm tra $$x\in\mathbb{R}^d$$, ánh xạ $$x$$ vào không gian $$\mathcal{H}$$ qua $$\phi(x)$$. Hàm giá trị khoảng cách đại số (decision score):

$$f(x)=\langle w,\phi(x)\rangle_{\mathcal{H}}-\rho=w^T\phi(x)-\rho$$

### Dạng đối ngẫu thông qua hàm hạt nhân (Dual Kernelized Representation)

Theo Định lý Biểu diễn (Representer Theorem), vector pháp tuyến tối ưu $$w^*$$ là tổ hợp tuyến tính thuần túy của các vector mẫu huấn luyện:

$$w^*=\sum_{i=1}^{N}\alpha_i\phi(x_i)=\Phi(X)^T\alpha$$

Thế vào hàm quyết định:

$$f(x)=\left(\sum_{i=1}^{N}\alpha_i\phi(x_i)\right)^T\phi(x)-\rho=\sum_{i=1}^{N}\alpha_i\langle\phi(x_i),\phi(x)\rangle_{\mathcal{H}}-\rho=\sum_{i=1}^{N}\alpha_i k(x_i,x)-\rho$$

### Xác định tập chỉ số của các Vector Hỗ trợ (Support Vectors)

$$SV=\{i\in\{1,\ldots,N\}\mid\alpha_i>0\}$$

### Công thức suy luận thực thi

$$f(x)=\sum_{i\in SV}\alpha_i k(x_i,x)-\rho$$

### Phân loại nhị phân phát hiện dị biệt

$$\hat{y}=\mathrm{sgn}(f(x))=\mathrm{sgn}\left(\sum_{i\in SV}\alpha_i k(x_i,x)-\rho\right)=\begin{cases}+1,&\text{nếu }f(x)\geq 0\text{ (Mẫu chuẩn / Inlier)}\\-1,&\text{nếu }f(x)<0\text{ (Bất thường / Outlier)}\end{cases}$$

## Chiếu kích thước (Dimension Tracking)

Xét ma trận hạt nhân kiểm tra $$K^*\in\mathbb{R}^{N^*\times N}$$ đo độ tương đồng giữa $$N^*$$ mẫu quan sát mới với $$N$$ mẫu huấn luyện:

$$f(X^*)=K^*\alpha-\rho\mathbf{1}_{N^*}\in\mathbb{R}^{N^*\times 1}$$

$$\hat{Y}^*=\mathrm{sgn}(f(X^*))\in\{-1,+1\}^{N^*\times 1}$$

Trong đó:

$$\underbrace{K^*}_{N^*\times N}\cdot\underbrace{\alpha}_{N\times 1}-\underbrace{\rho\mathbf{1}_{N^*}}_{N^*\times 1}\longrightarrow\underbrace{f(X^*)}_{N^*\times 1}$$

$$\mathrm{sgn}\left(\underbrace{f(X^*)}_{N^*\times 1}\right)\longrightarrow\underbrace{\hat{Y}^*}_{N^*\times 1}$$

Phép toán $$\mathrm{sgn}$$ được áp dụng theo từng phần tử (element-wise).

## Ý nghĩa toán học và hình học

### Siêu phẳng cô lập gốc tọa độ (Hyperplane Separating from the Origin)

Mô hình Schölkopf xem gốc tọa độ $$0_{\mathcal{H}}$$ trong không gian Hilbert là điểm đại diện duy nhất cho lớp bất thường (outlier). Siêu phẳng quyết định:

$$H_{w,\rho}=\{z\in\mathcal{H}\mid\langle w,z\rangle=\rho\}$$

phân tách tối đa đám mây dữ liệu $$\{\phi(x_i)\}_{i=1}^{N}$$ về một phía, đẩy gốc tọa độ $$0_{\mathcal{H}}$$ về phía đối diện.

### Khoảng cách hình học tới gốc tọa độ

Khoảng cách Euclid từ gốc tọa độ $$0_{\mathcal{H}}$$ đến siêu phẳng $$H_{w,\rho}$$ là:

$$\mathrm{dist}(0_{\mathcal{H}},H_{w,\rho})=\frac{|\rho|}{\|w\|_2}$$

Cực đại hóa khoảng cách này tương đương với việc nén chặt đám mây dữ liệu vào một nón lồi (Convex Cone) cách xa gốc tọa độ nhất có thể.

### Biên bao phi tuyến trong không gian gốc

Khi sử dụng hàm hạt nhân RBF, chuẩn của mọi điểm trong $$\mathcal{H}$$ là hằng số:

$$\|\phi(x)\|_{\mathcal{H}}^2=k(x,x)=1$$

Toàn bộ dữ liệu nằm trên một mặt cầu đơn vị. Siêu phẳng $$\langle w,\phi(x)\rangle=\rho$$ cắt mặt cầu này tạo thành một chỏm cầu bao bọc vùng tập trung mật độ cao của dữ liệu. Khi ánh xạ ngược về không gian $$\mathbb{R}^d$$, mặt cắt này tạo thành các đường bao khép kín phi tuyến (non-linear contour envelopes) bao quanh các cụm dữ liệu bình thường.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Suy dẫn từ Nguyên lý Phân tách Gốc Tọa độ và Điều chuẩn $$\nu$$

One-Class SVM (Schölkopf et al., 1999) giải bài toán ước lượng tập mức xác định miền hỗ trợ (Support Measure Estimation) của phân phối dữ liệu $$P$$:

$$R_\rho=\{x\in\mathbb{R}^d\mid f(x)\geq 0\}$$

Mục tiêu kép cần tối ưu hóa:

- **Cực đại hóa biên lề hình học:** Đẩy siêu phẳng càng xa gốc tọa độ càng tốt bằng cách tối đại hóa $$\rho$$ hoặc tối thiểu hóa $$\frac{1}{2}\|w\|_2^2$$.
- **Kiểm soát tỷ lệ vi phạm:** Cho phép một tỷ lệ nhỏ các điểm huấn luyện rơi vào phía bên kia của siêu phẳng (phía chứa gốc tọa độ) thông qua biến bù $$\xi_i\geq 0$$, với mức phạt trung bình được điều tiết bởi tham số $$\nu\in(0,1)$$.

### Ràng buộc phân tách nguyên thủy

$$\langle w,\phi(x_i)\rangle\geq\rho-\xi_i,\qquad\xi_i\geq 0,\qquad\forall i=1,\ldots,N$$

Hàm mục tiêu nguyên thủy theo công thức $$\nu$$-SVM:

$$J(w,\rho,\xi)=\frac{1}{2}\|w\|_2^2+\frac{1}{\nu N}\sum_{i=1}^{N}\xi_i-\rho$$

### 1. Dạng tổng đại số

$$\min_{w,\rho,\xi}\left[\frac{1}{2}w^Tw+\frac{1}{\nu N}\sum_{i=1}^{N}\xi_i-\rho\right]$$

Thỏa mãn:

$$w^T\phi(x_i)\geq\rho-\xi_i,\qquad i=1,\ldots,N$$

$$\xi_i\geq 0,\qquad i=1,\ldots,N$$

### 2. Dạng vector hóa ma trận

Định nghĩa ma trận:

$$\Phi=\Phi(X)\in\mathbb{R}^{N\times D}$$

Hàm mục tiêu:

$$J(w,\rho,\xi)=\frac{1}{2}w^Tw+\frac{1}{\nu N}\mathbf{1}_N^T\xi-\rho$$

Với các ràng buộc vector:

$$\Phi w\geq\rho\mathbf{1}_N-\xi$$

$$\xi\geq 0_N$$

### Kiểm tra kích thước vô hướng

$$J=\underbrace{\frac{1}{2}\underbrace{w^T}_{1\times D}\underbrace{w}_{D\times 1}}_{1\times 1}+\underbrace{\frac{1}{\nu N}\underbrace{\mathbf{1}_N^T}_{1\times N}\underbrace{\xi}_{N\times 1}}_{1\times 1}-\underbrace{\rho}_{1\times 1}\longrightarrow 1\times 1$$

# 4. Cơ chế Học & Tối ưu hóa (Dual Derivation, KKT & Offset Solution)

## Thiết lập Hàm Lagrange

Gán nhân tử Lagrange $$\alpha_i\geq 0$$ cho ràng buộc phân tách lề, và $$\beta_i\geq 0$$ cho ràng buộc biến bù không âm $$\xi_i\geq 0$$:

$$L(w,\rho,\xi,\alpha,\beta)=\frac{1}{2}w^Tw+\frac{1}{\nu N}\sum_{i=1}^{N}\xi_i-\rho-\sum_{i=1}^{N}\alpha_i(w^T\phi(x_i)-\rho+\xi_i)-\sum_{i=1}^{N}\beta_i\xi_i$$

## Điều kiện Karush-Kuhn-Tucker (KKT Conditions)

Hàm mục tiêu lồi và các ràng buộc affine, điều kiện KKT là điều kiện cần và đủ cho tính tối ưu toàn cục.

### Tính dừng vi phân (Stationarity)

$$\nabla_w L=w-\sum_{i=1}^{N}\alpha_i\phi(x_i)=0\implies w=\sum_{i=1}^{N}\alpha_i\phi(x_i)\tag{1}$$

$$\frac{\partial L}{\partial\rho}=-1+\sum_{i=1}^{N}\alpha_i=0\implies\sum_{i=1}^{N}\alpha_i=1\tag{2}$$

$$\frac{\partial L}{\partial\xi_i}=\frac{1}{\nu N}-\alpha_i-\beta_i=0\implies\alpha_i+\beta_i=\frac{1}{\nu N}\tag{3}$$

### Khả thi nguyên thủy (Primal Feasibility)

$$w^T\phi(x_i)-\rho+\xi_i\geq 0,\qquad\xi_i\geq 0,\qquad\forall i=1,\ldots,N$$

### Khả thi đối ngẫu (Dual Feasibility)

$$\alpha_i\geq 0,\qquad\beta_i\geq 0,\qquad\forall i=1,\ldots,N$$

Từ (3), vì $$\beta_i\geq 0\implies\alpha_i\leq\frac{1}{\nu N}$$. Kết hợp lại ta thu được ràng buộc hộp (Box Constraints):

$$0\leq\alpha_i\leq\frac{1}{\nu N},\qquad\forall i=1,\ldots,N$$

### Bù lỏng lẻo (Complementary Slackness)

$$\alpha_i(w^T\phi(x_i)-\rho+\xi_i)=0\tag{4}$$

$$\beta_i\xi_i=\left(\frac{1}{\nu N}-\alpha_i\right)\xi_i=0\tag{5}$$

## Suy dẫn Bài toán Đối ngẫu Wolfe (Wolfe Dual Problem)

Thế (1), (2), (3) vào hàm Lagrange $$L$$:

$$L_{\mathrm{dual}}=\frac{1}{2}w^Tw-w^T\sum_{i=1}^{N}\alpha_i\phi(x_i)+\rho\left(\sum_{i=1}^{N}\alpha_i-1\right)+\sum_{i=1}^{N}\left(\frac{1}{\nu N}-\alpha_i-\beta_i\right)\xi_i$$

Các số hạng chứa $$\rho$$ và $$\xi_i$$ triệt tiêu theo điều kiện dừng. Do đó:

$$L_{\mathrm{dual}}=-\frac{1}{2}\|w\|_2^2=-\frac{1}{2}\left(\sum_{i=1}^{N}\alpha_i\phi(x_i)\right)^T\left(\sum_{j=1}^{N}\alpha_j\phi(x_j)\right)=-\frac{1}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_jK_{ij}$$

Đưa về bài toán cực tiểu hóa toàn phương lồi chính tắc:

$$\min_{\alpha}\frac{1}{2}\sum_{i=1}^{N}\sum_{j=1}^{N}\alpha_i\alpha_jK_{ij}=\min_{\alpha}\frac{1}{2}\alpha^TK\alpha$$

Thỏa mãn các ràng buộc:

$$\sum_{i=1}^{N}\alpha_i=1,\qquad 0\leq\alpha_i\leq\frac{1}{\nu N},\qquad\forall i=1,\ldots,N$$

### Kiểm tra tính tương thích kích thước (Dimension Matching)

$$J_{\mathrm{dual}}=\frac{1}{2}\underbrace{\alpha^T}_{1\times N}\cdot\underbrace{K}_{N\times N}\cdot\underbrace{\alpha}_{N\times 1}\longrightarrow 1\times 1$$

Hàm mục tiêu đối ngẫu là một dạng toàn phương thuần nhất bậc hai của vector $$\alpha$$, không có thành phần tuyến tính bậc nhất.

## Giải Nghiệm Đóng cho Hệ số Ngưỡng $$\rho$$ (Offset Solution)

Hệ số chệch $$\rho$$ không xuất hiện trong bài toán đối ngẫu mà được khôi phục giải tích thông qua điều kiện bù lỏng lẻo KKT.

Xét một Free Support Vector $$x_k$$ thỏa mãn điều kiện nằm nghiêm ngặt giữa hai biên hộp:

$$0<\alpha_k<\frac{1}{\nu N}$$

Từ (5):

$$\beta_k>0\implies\xi_k=0$$

Từ (4):

$$w^T\phi(x_k)-\rho=0$$

Suy ra giá trị của $$\rho$$:

$$\rho=w^T\phi(x_k)=\sum_{i\in SV}\alpha_i k(x_i,x_k)$$

Để triệt tiêu sai số số học, giá trị $$\rho^*$$ được tính bằng trung bình cộng trên toàn bộ tập các Free Support Vectors:

$$S_{\mathrm{free}}=\left\{k\in\{1,\ldots,N\}\mid 0<\alpha_k<\frac{1}{\nu N}\right\}$$

$$\rho^*=\frac{1}{|S_{\mathrm{free}}|}\sum_{k\in S_{\mathrm{free}}}\left(\sum_{i\in SV}\alpha_iK_{ik}\right)$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Ý nghĩa Thống kê và Chặn Tham số của Siêu tham số $$\nu$$ (The $$\nu$$-Property)

Tham số $$\nu\in(0,1)$$ mang bản chất thống kê xác định trực tiếp tỷ lệ các điểm biên và điểm dị biệt.

### Định lý

$$\nu$$ là một chặn trên (Upper Bound) của tỷ lệ các điểm vi phạm lề (Outliers / Margin Errors, tức các điểm có $$\xi_i>0$$ hay $$f(x_i)<0$$):

$$\frac{N_{\mathrm{outlier}}}{N}\leq\nu$$

$$\nu$$ là một chặn dưới (Lower Bound) của tỷ lệ các Vector Hỗ trợ (Support Vectors, tức các điểm có $$\alpha_i>0$$):

$$\frac{N_{\mathrm{SV}}}{N}\geq\nu$$

### Chứng minh giải tích

Đặt:

$$N_{\mathrm{outlier}}=|\{i\mid\xi_i>0\}|$$

Nếu $$\xi_i>0$$, từ (5) suy ra $$\beta_i=0$$. Kết hợp (3):

$$\alpha_i=\frac{1}{\nu N}$$

Áp dụng ràng buộc chuẩn hóa $$\sum_{i=1}^{N}\alpha_i=1$$:

$$1=\sum_{i=1}^{N}\alpha_i\geq\sum_{i:\xi_i>0}\alpha_i=\sum_{i:\xi_i>0}\frac{1}{\nu N}=\frac{N_{\mathrm{outlier}}}{\nu N}\implies\frac{N_{\mathrm{outlier}}}{N}\leq\nu$$

Đặt:

$$N_{\mathrm{SV}}=|\{i\mid\alpha_i>0\}|$$

Do $$\alpha_i\leq\frac{1}{\nu N}$$ với mọi $$i$$:

$$1=\sum_{i=1}^{N}\alpha_i=\sum_{i:\alpha_i>0}\alpha_i\leq\sum_{i:\alpha_i>0}\frac{1}{\nu N}=\frac{N_{\mathrm{SV}}}{\nu N}\implies\frac{N_{\mathrm{SV}}}{N}\geq\nu$$

Khi $$N\to\infty$$, nếu phân phối cơ sở của dữ liệu là liên tục, tỷ lệ các Support Vectors nằm chính xác trên siêu phẳng lề (các điểm thỏa mãn $$0<\alpha_i<\frac{1}{\nu N}$$) tiến về 0, kéo theo:

$$\lim_{N\to\infty}\frac{N_{\mathrm{outlier}}}{N}=\nu$$

Tham số $$\nu$$ chính là tỷ lệ ngoại lai kỳ vọng (prior expected contamination rate) trong tập dữ liệu.

## Sự tương đương giữa One-Class SVM và Support Vector Data Description (SVDD)

Một hướng tiếp cận khác cho bài toán một lớp là Support Vector Data Description (Tax & Duin, 2004): tìm một hình cầu siêu việt nhỏ nhất có tâm $$a\in\mathcal{H}$$ và bán kính $$R>0$$ bao bọc toàn bộ dữ liệu:

$$\min_{R,a,\xi}R^2+\frac{1}{\nu N}\sum_{i=1}^{N}\xi_i$$

Sao cho:

$$\|\phi(x_i)-a\|_{\mathcal{H}}^2\leq R^2+\xi_i,\qquad\xi_i\geq 0$$

### Khai triển khoảng cách chuẩn

$$\|\phi(x_i)-a\|_{\mathcal{H}}^2=\langle\phi(x_i),\phi(x_i)\rangle-2\langle a,\phi(x_i)\rangle+\|a\|_{\mathcal{H}}^2$$

### Định lý tương đương khi sử dụng Hạt nhân Chuẩn hóa

Nếu hàm hạt nhân thỏa mãn tính chất chuẩn hóa đẳng cự:

$$k(x,x)=\|\phi(x)\|_{\mathcal{H}}^2=C_{\mathrm{norm}},\qquad\forall x$$

Ví dụ điển hình là Gaussian RBF Kernel:

$$k_{\mathrm{RBF}}(x,x)=\exp(0)=1$$

Khi đó:

$$\|\phi(x_i)-a\|_{\mathcal{H}}^2\leq R^2+\xi_i\iff C_{\mathrm{norm}}-2\langle a,\phi(x_i)\rangle+\|a\|_{\mathcal{H}}^2\leq R^2+\xi_i$$

Suy ra:

$$\langle a,\phi(x_i)\rangle\geq\frac{C_{\mathrm{norm}}+\|a\|_{\mathcal{H}}^2-R^2}{2}-\frac{\xi_i}{2}$$

Đặt:

$$w=a,\qquad\rho=\frac{C_{\mathrm{norm}}+\|a\|_{\mathcal{H}}^2-R^2}{2},\qquad\tilde{\xi}_i=\frac{\xi_i}{2}$$

Hệ phương trình tối ưu và bài toán đối ngẫu của SVDD suy biến và trùng khớp hoàn toàn với bài toán One-Class SVM của Schölkopf. Mặt cầu bao nhỏ nhất trong $$\mathcal{H}$$ chính là giao của mặt cầu đơn vị với nửa không gian tạo bởi siêu phẳng phân tách gốc tọa độ.

## Vai trò Độc tôn của RBF Kernel đối với Phân tách Gốc Tọa độ

Việc lựa chọn hàm hạt nhân trong One-Class SVM mang tính quyết định đến tính đúng đắn toán học của mô hình.

### Thất bại của Linear Kernel

$$k(x,z)=x^Tz$$

Nếu dữ liệu trong không gian gốc $$\mathbb{R}^d$$ phân bố bao quanh gốc tọa độ (ví dụ phân phối chuẩn đa biến $$\mathcal{N}(0,\Sigma)$$), không tồn tại bất kỳ siêu phẳng tuyến tính nào có thể tách rời cụm dữ liệu này khỏi gốc tọa độ mà không cắt ngang qua đám mây dữ liệu. Khi đó, bài toán nguyên thủy rơi vào trạng thái vi phạm lề nghiêm trọng và mất hoàn toàn khả năng phát hiện biên bao quanh tâm.

### Tính ưu việt của Gaussian RBF Kernel

Ánh xạ của RBF Kernel thỏa mãn:

$$k(x,z)=\exp(-\gamma\|x-z\|_2^2)>0,\qquad\forall x,z\in\mathbb{R}^d$$

Do mọi phần tử của ma trận Gram đều dương:

$$K_{ij}>0$$

toàn bộ các vector $$\{\phi(x_i)\}_{i=1}^{N}$$ đều nằm trọn vẹn trong cùng một góc phần tư dương (Orthant) của không gian Hilbert vô hạn chiều.

Tích vô hướng với gốc tọa độ:

$$\langle\phi(x),0_{\mathcal{H}}\rangle=0$$

Trong khi tích vô hướng nội tại giữa các điểm luôn thỏa mãn:

$$\langle\phi(x_i),\phi(x_j)\rangle>0$$

Đám mây dữ liệu luôn luôn khả phân tuyến tính tuyệt đối với gốc tọa độ $$0_{\mathcal{H}}$$ trong không gian Hilbert của RBF Kernel. Siêu phẳng phân tách luôn tồn tại nghiệm khả thi với khoảng cách dương:

$$\rho>0$$