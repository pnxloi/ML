# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Tổng số lượng mẫu quan sát trên toàn tập dữ liệu | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng trong không gian gốc (Input dimension) | Vô hướng | $$\mathbb{N}^*$$ |
| $$C$$ | Số lượng lớp phân loại rời rạc đa lớp | Vô hướng | $$\mathbb{N}_{\geq 3}^*$$ |
| $$k$$ | Số chiều của không gian con chiếu ($$k\leq\min(d,C-1)$$) | Vô hướng | $$\mathbb{N}^*$$ |
| $$N_c$$ | Số lượng mẫu thuộc lớp $$c\in\{1,2,\dots,C\}$$ | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu quan sát toàn cục (Design Matrix) | $$N\times d$$ | $$\mathbb{R}^{N\times d}$$ |
| $$X_c$$ | Ma trận con chứa các mẫu thuộc riêng lớp $$c$$ | $$N_c\times d$$ | $$\mathbb{R}^{N_c\times d}$$ |
| $$x_{c,i}$$ | Vector đặc trưng của mẫu thứ $$i$$ trong lớp $$c$$ | $$d\times1$$ | $$\mathbb{R}^{d\times1}$$ |
| $$\boldsymbol{\mu}_c$$ | Vector trọng tâm (Mean vector) của lớp $$c$$ | $$d\times1$$ | $$\mathbb{R}^{d\times1}$$ |
| $$\boldsymbol{\mu}$$ | Vector trọng tâm toàn cục của toàn bộ dữ liệu | $$d\times1$$ | $$\mathbb{R}^{d\times1}$$ |
| $$M$$ | Ma trận trọng tâm các lớp căn chỉnh tâm toàn cục | $$C\times d$$ | $$\mathbb{R}^{C\times d}$$ |
| $$D_N$$ | Ma trận đường chéo chứa số lượng mẫu của từng lớp | $$C\times C$$ | $$\mathbb{R}_{>0}^{C\times C}$$ |
| $$S_W$$ | Ma trận tán xạ nội lớp gộp (Pooled Within-class Scatter) | $$d\times d$$ | $$\mathbb{S}_{++}^d$$ |
| $$S_B$$ | Ma trận tán xạ liên lớp (Between-class Scatter) | $$d\times d$$ | $$\mathbb{S}_+^d$$ |
| $$S_T$$ | Ma trận tán xạ toàn phần (Total Scatter: $$S_T=S_W+S_B$$) | $$d\times d$$ | $$\mathbb{S}_+^d$$ |
| $$W$$ | Ma trận biến đổi chiếu đa chiều (Projection Matrix) | $$d\times k$$ | $$\mathbb{R}^{d\times k}$$ |
| $$Z$$ | Ma trận tọa độ trong không gian con thu giảm ($$Z=XW$$) | $$N\times k$$ | $$\mathbb{R}^{N\times k}$$ |
| $$\Lambda$$ | Ma trận đường chéo chứa các giá trị riêng tổng quát | $$k\times k$$ | $$\mathbb{R}^{k\times k}$$ |
| $$\boldsymbol{\pi}$$ | Vector xác suất tiên nghiệm của các lớp ($$\pi_c=N_c/N$$) | $$C\times1$$ | $$\Delta^{C-1}\subset[0,1]^{C\times1}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Ma trận dữ liệu toàn cục $$X$$ được ghép nối theo từng khối lớp:

$$X=\begin{bmatrix}X_1\\X_2\\\vdots\\X_C\end{bmatrix}\in\mathbb{R}^{N\times d},\quad\text{với }X_c=\begin{bmatrix}x_{c,1}^T\\x_{c,2}^T\\\vdots\\x_{c,N_c}^T\end{bmatrix}=\begin{bmatrix}x_{c,11}&\cdots&x_{c,1d}\\\vdots&\ddots&\vdots\\x_{c,N_c1}&\cdots&x_{c,N_cd}\end{bmatrix}\in\mathbb{R}^{N_c\times d}$$

Các vector kỳ vọng của lớp và toàn cục:

$$\boldsymbol{\mu}_c=\frac{1}{N_c}X_c^T\mathbf{1}_{N_c}\in\mathbb{R}^{d\times1},\quad\boldsymbol{\mu}=\frac{1}{N}X^T\mathbf{1}_N=\sum_{c=1}^{C}\frac{N_c}{N}\boldsymbol{\mu}_c\in\mathbb{R}^{d\times1}$$

Ma trận trọng tâm sai lệch $$M$$ và ma trận kích thước lớp $$D_N$$:

$$M=\begin{bmatrix}(\boldsymbol{\mu}_1-\boldsymbol{\mu})^T\\(\boldsymbol{\mu}_2-\boldsymbol{\mu})^T\\\vdots\\(\boldsymbol{\mu}_C-\boldsymbol{\mu})^T\end{bmatrix}\in\mathbb{R}^{C\times d},\quad D_N=\begin{bmatrix}N_1&0&\cdots&0\\0&N_2&\cdots&0\\\vdots&\vdots&\ddots&\vdots\\0&0&\cdots&N_C\end{bmatrix}\in\mathbb{R}^{C\times C}$$

Ma trận chiếu $$W$$ tập hợp $$k$$ vector trực giao tổng quát:

$$W=\begin{bmatrix}w_1&w_2&\cdots&w_k\end{bmatrix}=\begin{bmatrix}w_{11}&w_{12}&\cdots&w_{1k}\\w_{21}&w_{22}&\cdots&w_{2k}\\\vdots&\vdots&\ddots&\vdots\\w_{d1}&w_{d2}&\cdots&w_{dk}\end{bmatrix}\in\mathbb{R}^{d\times k}$$

# 2. Quy trình tính toán (Forward Pass)

Quy trình tính toán của Multi-class LDA bao gồm hai pha: Ánh xạ nén chiều (Dimensionality Reduction) và Phân loại Bayes Đa lớp (Multi-class Classification).

## 2.1. Ánh xạ nén chiều (Forward Projection)

Cho một điểm dữ liệu mới $$x\in\mathbb{R}^{d\times1}$$, phép chiếu biến đổi affine đưa $$x$$ về vector tọa độ tiềm ẩn $$z\in\mathbb{R}^{k\times1}$$:

$$z=W^Tx$$

Áp dụng trên toàn bộ ma trận dữ liệu $$X\in\mathbb{R}^{N\times d}$$:

$$Z=XW$$

**Chiếu kích thước (Dimension Tracking):**

$$Z=\underbrace{X}_{N\times d}\cdot\underbrace{W}_{d\times k}\longrightarrow(N\times k)$$

## 2.2. Phân loại Bayes trong không gian chiếu (Subspace Classification)

Sau khi chiếu qua ma trận $$W$$, các tham số thống kê của từng lớp $$c$$ biến đổi thành:

**Vector trọng tâm chiếu:**

$$\boldsymbol{\mu}_{z,c}=W^T\boldsymbol{\mu}_c\in\mathbb{R}^{k\times1}$$

**Ma trận hiệp phương sai gộp chiếu:**

$$\Sigma_z=W^T\Sigma W\in\mathbb{R}^{k\times k},\quad\text{với }\Sigma=\frac{1}{N-C}S_W$$

Do $$W^TS_WW=I_k$$ (như được chứng minh ở Phần 4), ma trận hiệp phương sai trong không gian chiếu trở thành ma trận cầu đẳng hướng tỷ lệ:

$$\Sigma_z=\frac{1}{N-C}W^TS_WW=\frac{1}{N-C}I_k=\sigma_z^2I_k$$

Phân loại mẫu kiểm tra $$x$$ dựa trên nguyên tắc Cực đại Hậu nghiệm (MAP):

$$\hat{y}=\arg\max_{c\in\{1,\dots,C\}}P(Y=c\mid z)=\arg\max_{c\in\{1,\dots,C\}}\left[\ln P(z\mid Y=c)+\ln\pi_c\right]$$

Giả định phân phối chuẩn đa biến $$z\mid Y=c\sim\mathcal{N}(\boldsymbol{\mu}_{z,c},\Sigma_z)$$:

$$\ln P(z\mid Y=c)=-\frac{k}{2}\ln(2\pi)-\frac{1}{2}\ln|\Sigma_z|-\frac{1}{2}(z-\boldsymbol{\mu}_{z,c})^T\Sigma_z^{-1}(z-\boldsymbol{\mu}_{z,c})$$

Do $$\Sigma_z=\sigma_z^2I_k$$, nghịch đảo $$\Sigma_z^{-1}=\frac{1}{\sigma_z^2}I_k$$, định thức $$|\Sigma_z|=(\sigma_z^2)^k$$ là như nhau với mọi lớp. Rút gọn hàm phân biệt:

$$\delta_c(z)=-\frac{1}{2\sigma_z^2}\|z-\boldsymbol{\mu}_{z,c}\|_2^2+\ln\pi_c$$

Khai triển chuẩn Euclid:

$$\|z-\boldsymbol{\mu}_{z,c}\|_2^2=z^Tz-2\boldsymbol{\mu}_{z,c}^Tz+\boldsymbol{\mu}_{z,c}^T\boldsymbol{\mu}_{z,c}$$

Lược bỏ số hạng $$z^Tz$$ bất biến theo $$c$$, thu được hàm phân biệt tuyến tính trực tiếp trên không gian con:

$$\delta_c(z)=z^T\left(\frac{1}{\sigma_z^2}\boldsymbol{\mu}_{z,c}\right)-\frac{1}{2\sigma_z^2}\|\boldsymbol{\mu}_{z,c}\|_2^2+\ln\pi_c$$

Thay $$z=W^Tx$$ và $$\boldsymbol{\mu}_{z,c}=W^T\boldsymbol{\mu}_c$$ để quy đổi về không gian gốc:

$$\delta_c(x)=x^T\underbrace{\left(\frac{1}{\sigma_z^2}WW^T\boldsymbol{\mu}_c\right)}_{w_c^*}+\underbrace{\left(-\frac{1}{2\sigma_z^2}\boldsymbol{\mu}_c^TWW^T\boldsymbol{\mu}_c+\ln\pi_c\right)}_{b_c^*}$$

**Chiếu kích thước (Dimension Tracking):**

$$\begin{aligned}w_c^*&=\frac{1}{\sigma_z^2}\underbrace{W}_{d\times k}\cdot\underbrace{W^T}_{k\times d}\cdot\underbrace{\boldsymbol{\mu}_c}_{d\times1}\longrightarrow(d\times1)\\b_c^*&=-\frac{1}{2\sigma_z^2}\underbrace{\boldsymbol{\mu}_c^T}_{1\times d}\cdot\underbrace{W}_{d\times k}\cdot\underbrace{W^T}_{k\times d}\cdot\underbrace{\boldsymbol{\mu}_c}_{d\times1}+\underbrace{\ln\pi_c}_{1\times1}\longrightarrow(1\times1)\\\delta_c(x)&=\underbrace{x^T}_{1\times d}\cdot\underbrace{w_c^*}_{d\times1}+\underbrace{b_c^*}_{1\times1}\longrightarrow(1\times1)\end{aligned}$$

**Quyết định nhãn:**

$$\hat{y}=\arg\max_{c\in\{1,\dots,C\}}\delta_c(x)$$

## Ý nghĩa toán học và hình học

**Cấu trúc Voronoi có trọng số (Weighted Voronoi Tessellation):** Trong không gian chiếu $$\mathbb{R}^k$$, do ma trận hiệp phương sai là ma trận tỷ lệ của đơn vị ($$\Sigma_z\propto I_k$$), khoảng cách Mahalanobis suy biến thành khoảng cách Euclid thông thường. Không gian $$\mathbb{R}^k$$ bị phân hoạch thành $$C$$ ô lồi Voronoi (Convex Polyhedral Cells). Tâm của mỗi ô là $$\boldsymbol{\mu}_{z,c}$$, và kích thước của ô được điều chỉnh bởi số hạng tiên nghiệm $$\ln\pi_c$$.

**Mặt biên phân chia từng cặp (Pairwise Planar Boundaries):** Ranh giới phân định giữa hai lớp bất kỳ $$i$$ và $$j$$ ($$i\neq j$$) được xác định bởi phương trình:

$$\delta_i(x)=\delta_j(x)\iff x^T(w_i^*-w_j^*)+(b_i^*-b_j^*)=0$$

Đây là một siêu phẳng tuyến tính $$d-1$$ chiều trong $$\mathbb{R}^d$$ (hoặc $$k-1$$ chiều trong $$\mathbb{R}^k$$). Vùng quyết định của mỗi lớp là giao của $$C-1$$ nửa không gian đóng, tạo thành các khối đa diện lồi (Convex Polyhedra).

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Bản chất của các Ma trận Tán xạ Đa lớp

### Ma trận tán xạ nội lớp (Within-class Scatter Matrix $$S_W$$)

Đo lường độ phân tán cục bộ của các mẫu quanh tâm lớp tương ứng:

$$S_W=\sum_{c=1}^{C}\sum_{i=1}^{N_c}(x_{c,i}-\boldsymbol{\mu}_c)(x_{c,i}-\boldsymbol{\mu}_c)^T\in\mathbb{R}^{d\times d}$$

Biểu diễn dạng khối dữ liệu ma trận:

$$S_W=\sum_{c=1}^{C}X_c^T\left(I_{N_c}-\frac{1}{N_c}\mathbf{1}_{N_c}\mathbf{1}_{N_c}^T\right)X_c=\sum_{c=1}^{C}X_c^TH_{N_c}X_c$$

với $$H_{N_c}=I_{N_c}-\frac{1}{N_c}\mathbf{1}_{N_c}\mathbf{1}_{N_c}^T$$ là ma trận tập trung hóa (Centering Matrix).

### Ma trận tán xạ liên lớp (Between-class Scatter Matrix $$S_B$$)

Đo lường mức độ tách biệt giữa các tâm lớp với trọng tâm toàn cục:

$$S_B=\sum_{c=1}^{C}N_c(\boldsymbol{\mu}_c-\boldsymbol{\mu})(\boldsymbol{\mu}_c-\boldsymbol{\mu})^T\in\mathbb{R}^{d\times d}$$

Biểu diễn dạng ma trận hóa thu gọn qua $$M$$ và $$D_N$$:

$$S_B=M^TD_NM$$

## Mở rộng Tiêu chuẩn Fisher sang Đa chiều (Generalized Fisher Criterion)

Khi dữ liệu được chiếu xuống không gian $$k$$ chiều qua $$W\in\mathbb{R}^{d\times k}$$, các ma trận tán xạ biến đổi thành:

$$S_W^{(Z)}=W^TS_WW\in\mathbb{R}^{k\times k},\quad S_B^{(Z)}=W^TS_BW\in\mathbb{R}^{k\times k}$$

Mục tiêu là cực đại hóa sự phân tán liên lớp đồng thời nén chặt sự phân tán nội lớp. Tuy nhiên, với $$k>1$$, $$S_W^{(Z)}$$ và $$S_B^{(Z)}$$ là các ma trận $$k\times k$$, không thể chia trực tiếp như các đại lượng vô hướng.

### Thước đo thể tích elip qua định thức (Determinant as Hyper-ellipsoid Volume)

Định thức của một ma trận hiệp phương sai/tán xạ tỷ lệ với bình phương thể tích của elip tán xạ trong $$\mathbb{R}^k$$:

$$\operatorname{Vol}(\mathcal{E})\propto\sqrt{\det(W^TSW)}$$

Do đó, tỷ số giữa thể tích tán xạ giữa các lớp và thể tích tán xạ trong nội bộ từng lớp được lượng hóa bằng Tỷ số Định thức Rayleigh Tổng quát.

### 1. Dạng vô hướng đại số

$$J(W)=\frac{\det(W^TS_BW)}{\det(W^TS_WW)}$$

**Tiêu chuẩn tương đương thay thế (thước đo tổng phương sai qua toán tử vết):**

$$J_{\mathrm{tr}}(W)=\mathrm{tr}\left((W^TS_WW)^{-1}(W^TS_BW)\right)$$

### 2. Dạng vector hóa ma trận

Khai triển hàm mục tiêu chính tắc:

$$J(W)=\det\left((W^TS_WW)^{-1}(W^TS_BW)\right)$$

**Kiểm tra kích thước vô hướng:**

$$W^TS_WW=\underbrace{W^T}_{k\times d}\cdot\underbrace{S_W}_{d\times d}\cdot\underbrace{W}_{d\times k}\in\mathbb{R}^{k\times k}\implies\det(W^TS_WW)\in\mathbb{R}$$

$$W^TS_BW=\underbrace{W^T}_{k\times d}\cdot\underbrace{S_B}_{d\times d}\cdot\underbrace{W}_{d\times k}\in\mathbb{R}^{k\times k}\implies\det(W^TS_BW)\in\mathbb{R}$$

$$\implies J(W)=\frac{\det(W^TS_BW)}{\det(W^TS_WW)}\in\mathbb{R}^+$$

# 4. Cơ chế Học & Tối ưu hóa (Generalized Eigenvalue Problem & Closed-form Solution)

## Tính bất biến của hàm mục tiêu dưới phép biến đổi tuyến tính

Với mọi ma trận khả nghịch bất kỳ $$A\in\mathbb{R}^{k\times k}$$, xét phép thay thế $$W'=WA$$:

$$\begin{aligned}J(WA)&=\frac{\det((WA)^TS_B(WA))}{\det((WA)^TS_W(WA))}=\frac{\det(A^T(W^TS_BW)A)}{\det(A^T(W^TS_WW)A)}\\&=\frac{\det(A^T)\det(W^TS_BW)\det(A)}{\det(A^T)\det(W^TS_WW)\det(A)}=\frac{\det(W^TS_BW)}{\det(W^TS_WW)}=J(W)\end{aligned}$$

**Ý nghĩa:** Giá trị của $$J(W)$$ chỉ phụ thuộc vào không gian con (Subspace) sinh bởi các cột của $$W$$, hoàn toàn độc lập với việc lựa chọn hệ cơ sở cụ thể cho không gian con đó.

## Chuyển đổi bài toán tối ưu hóa có ràng buộc ma trận

Do tính bất biến co giãn, ta cố định mẫu số bằng phép chuẩn hóa trực giao tổng quát:

$$\max_{W\in\mathbb{R}^{d\times k}}\det(W^TS_BW)\quad\text{sao cho}\quad W^TS_WW=I_k$$

Áp dụng phương pháp Nhân tử Lagrange đa biến. Hàm Lagrange được thiết lập với ma trận nhân tử đối xứng $$\Lambda\in\mathbb{R}^{k\times k}$$:

$$\mathcal{L}(W,\Lambda)=\ln\det(W^TS_BW)-\mathrm{tr}\left(\Lambda(W^TS_WW-I_k)\right)$$

## Giải tích vi phân ma trận tìm điểm dừng

Sử dụng các công thức đạo hàm ma trận chính tắc:

$$\frac{\partial\ln\det(W^TAW)}{\partial W}=2AW(W^TAW)^{-1}$$

với $$A$$ đối xứng.

$$\frac{\partial\mathrm{tr}(\Lambda W^TS_WW)}{\partial W}=2S_WW\Lambda$$

với $$\Lambda,S_W$$ đối xứng.

Lấy đạo hàm riêng của $$\mathcal{L}$$ theo ma trận $$W$$:

$$\nabla_W\mathcal{L}=2S_BW(W^TS_BW)^{-1}-2S_WW\Lambda$$

Cho gradient triệt tiêu bằng ma trận $$\mathbf{0}_{d\times k}$$:

$$S_BW(W^TS_BW)^{-1}=S_WW\Lambda\iff S_BW=S_WW\left(\Lambda(W^TS_BW)\right)$$

Đặt $$\widetilde{\Lambda}=\Lambda(W^TS_BW)\in\mathbb{R}^{k\times k}$$. Vì $$\widetilde{\Lambda}$$ là ma trận thực đối xứng (có thể chéo hóa được qua biến đổi trực giao của hệ cơ sở $$W$$), ta chéo hóa $$\widetilde{\Lambda}=VDV^T$$ với $$D=\mathrm{diag}(\lambda_1,\lambda_2,\dots,\lambda_k)$$. Bằng cách chọn hệ cơ sở trực chuẩn cho không gian con, phương trình suy biến về Hệ phương trình Trị riêng Tổng quát đồng thời:

$$S_BW=S_BW D$$

Khai triển theo từng cột $$w_j$$ ($$j=1,\dots,k$$) của ma trận $$W$$:

$$S_Bw_j=\lambda_jS_Ww_j$$

Giả sử $$S_W$$ khả nghịch ($$S_W\succ0$$), nhân hai vế với $$S_W^{-1}$$:

$$S_W^{-1}S_Bw_j=\lambda_jw_j$$

## Giá trị cực đại của hàm mục tiêu

Tại điểm tối ưu thỏa mãn $$S_BW=S_WWD$$ và $$W^TS_WW=I_k$$:

$$W^TS_BW=W^TS_WWD=I_kD=D$$

Thay vào hàm mục tiêu định thức:

$$J(W^*)=\frac{\det(W^{*T}S_BW^*)}{\det(W^{*T}S_WW^*)}=\frac{\det(D)}{\det(I_k)}=\prod_{j=1}^{k}\lambda_j$$

Để tối đa hóa tích $$\prod_{j=1}^{k}\lambda_j$$, các cột của $$W^*$$ bắt buộc phải là $$k$$ vector riêng tổng quát ứng với $$k$$ giá trị riêng lớn nhất của ma trận $$S_W^{-1}S_B$$.

## Thuật toán Nghiệm đóng qua Biến đổi Làm trắng (Whitening Transformation)

Ma trận $$S_W^{-1}S_B$$ nhìn chung không đối xứng, gây khó khăn cho các thuật toán tìm trị riêng tiêu chuẩn. Ta giải nghiệm đóng thông qua phân rã Cholesky hoặc phổ của $$S_W$$.

**Phân rã ma trận $$S_W$$:** Vì $$S_W\succ0$$, tồn tại căn bậc hai đối xứng $$S_W^{1/2}$$ và nghịch đảo $$S_W^{-1/2}$$:

$$S_W=S_W^{1/2}S_W^{1/2}\implies S_W^{-1/2}S_WS_W^{-1/2}=I_d$$

**Biến đổi ma trận $$S_B$$:** Định nghĩa ma trận tán xạ liên lớp đã chuẩn hóa (Whitened Scatter Matrix):

$$\widetilde{S}_B=S_W^{-1/2}S_BS_W^{-1/2}\in\mathbb{R}^{d\times d}$$

Do $$S_B$$ đối xứng nên $$\widetilde{S}_B$$ là ma trận đối xứng thực xác định bán dương.

**Phân rã phổ của $$\widetilde{S}_B$$:**

$$\widetilde{S}_Bu_j=\lambda_ju_j,\quad\text{với }U=\begin{bmatrix}u_1&\cdots&u_k\end{bmatrix}\in\mathbb{R}^{d\times k},\quad U^TU=I_k$$

**Khôi phục ma trận chiếu tối ưu $$W^*$$:**

$$w_j^*=S_W^{-1/2}u_j\implies W^*=S_W^{-1/2}U\in\mathbb{R}^{d\times k}$$

**Kiểm tra điều kiện trực chuẩn hóa:**

$$W^{*T}S_WW^*=(S_W^{-1/2}U)^TS_W(S_W^{-1/2}U)=U^T(S_W^{-1/2}S_WS_W^{-1/2})U=U^TI_dU=U^TU=I_k$$

Điều kiện ràng buộc được thỏa mãn tuyệt đối.

### Kiểm tra tính tương thích kích thước (Dimension Matching)

$$W^*=\underbrace{S_W^{-1/2}}_{d\times d}\cdot\underbrace{U}_{d\times k}=(d\times k)\equiv\mathrm{shape}(W)$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Giới hạn Hạng Đại số của Không gian Chiếu (Rank Constraint)

Ma trận tán xạ liên lớp $$S_B$$ có dạng:

$$S_B=M^TD_NM=\sum_{c=1}^{C}N_c(\boldsymbol{\mu}_c-\boldsymbol{\mu})(\boldsymbol{\mu}_c-\boldsymbol{\mu})^T$$

Ma trận $$M\in\mathbb{R}^{C\times d}$$ chứa các vector $$\left(\boldsymbol{\mu}_c-\boldsymbol{\mu}\right)^T$$ tại từng hàng.

Xét tổ hợp tuyến tính các hàng của $$M$$ với trọng số $$N_c$$:

$$\sum_{c=1}^{C}N_c(\boldsymbol{\mu}_c-\boldsymbol{\mu})^T=\left(\sum_{c=1}^{C}N_c\boldsymbol{\mu}_c^T\right)-\left(\sum_{c=1}^{C}N_c\right)\boldsymbol{\mu}^T=N\boldsymbol{\mu}^T-N\boldsymbol{\mu}^T=\mathbf{0}^T$$

Tồn tại một liên hệ phụ thuộc tuyến tính giữa $$C$$ hàng của ma trận $$M$$. Do đó:

$$\mathrm{rank}(M)\leq C-1$$

Áp dụng bất đẳng thức Sylvester về hạng của tích ma trận:

$$\mathrm{rank}(S_B)=\mathrm{rank}(M^TD_NM)\leq\mathrm{rank}(M)\leq\min(d,C-1)$$

Ma trận $$S_W^{-1}S_B$$ có hạng bằng hạng của $$S_B$$:

$$\mathrm{rank}(S_W^{-1}S_B)\leq\min(d,C-1)$$

**Hệ quả toán học sâu sắc:**

Phương trình đặc trưng của $$S_W^{-1}S_B$$ chỉ có tối đa $$C-1$$ giá trị riêng dương nghiêm ngặt:

$$\lambda_1\geq\lambda_2\geq\dots\geq\lambda_{C-1}>0=\lambda_C=\dots=\lambda_d$$

Số chiều không gian con hữu ích $$k$$ bị chặn trên tuyệt đối bởi $$C-1$$, bất kể số chiều dữ liệu ban đầu $$d$$ có thể lên tới hàng triệu:

$$k\leq\min(d,C-1)$$

Việc lựa chọn số chiều chiếu $$k>C-1$$ hoàn toàn vô nghĩa về mặt tối ưu phân biệt, vì các hướng chiếu từ vị trí thứ $$C$$ trở đi ứng với $$\lambda_j=0$$, nghĩa là không đóng góp thêm bất kỳ khả năng phân tách liên lớp nào.

## So sánh Hình thái Biến đổi: PCA vs. Multi-class LDA qua Bổ đề Phổ

Phép biến đổi của Multi-class LDA thực chất là một chuỗi hai phép biến đổi hình học liên tiếp:

1. **Làm trắng dữ liệu nội lớp (Whitening via $$S_W^{-1/2}$$):** Biến đổi toàn bộ các đám mây dữ liệu elip thành các quả cầu đẳng hướng, triệt tiêu mọi tương quan nội tại giữa các đặc trưng ban đầu.
2. **Phân tích thành phần chính (PCA) trên tâm các lớp:** Chiếu các tâm lớp đã làm trắng lên các trục có độ phân tán lớn nhất thông qua phân rã phổ ma trận $$\widetilde{S}_B=S_W^{-1/2}S_BS_W^{-1/2}$$.

| Tiêu chí so sánh | Principal Component Analysis (PCA) | Multi-class LDA |
|---|---|---|
| Không gian bảo toàn | Cực đại hóa phương sai toàn phần $$S_T$$ | Cực đại hóa tỷ số $$S_B$$ trên $$S_W$$ |
| Hệ trục tọa độ | Trục trực giao Euclid tiêu chuẩn: $$W^TW=I_k$$ | Trục trực giao tổng quát theo metric nội lớp: $$W^TS_WW=I_k$$ |
| Số chiều nén tối đa | $$\min(N-1,d)$$ | $$\min(d,C-1)$$ |
| Độ nhạy với quy mô | Bị chi phối bởi các đặc trưng có phương sai lớn | Bất biến với các phép co giãn tỉ lệ tuyến tính không suy biến |

## Vấn đề Khuyết hạng Ma trận Nội lớp ($$S_W$$ Singularity / Small Sample Size Problem)

Khi kích thước mẫu không đủ lớn so với số chiều ($$N<d+C$$):

$$\mathrm{rank}(S_W)\leq N-C<d$$

Ma trận $$S_W$$ trở nên suy biến (Singular), không thể tính trực tiếp $$S_W^{-1}$$ hay phân rã Cholesky.

### Giải pháp Giải tích Phổ (PCA-LDA / Fisherfaces Method)

Để khắc phục tính suy biến, thuật toán chia quy trình chiếu làm hai giai đoạn độc lập:

$$W=W_{\mathrm{PCA}}W_{\mathrm{LDA}}$$

Sử dụng PCA để giảm chiều không gian từ $$d$$ xuống $$d_1\leq N-C$$, loại bỏ không gian hạt nhân rỗng (Null space) của $$S_W$$:

$$W_{\mathrm{PCA}}\in\mathbb{R}^{d\times d_1},\quad\text{sao cho }\widetilde{S}_W=W_{\mathrm{PCA}}^TS_WW_{\mathrm{PCA}}\succ0$$

Áp dụng LDA chuẩn trên không gian đã thu giảm $$d_1$$ chiều:

$$W_{\mathrm{LDA}}\in\mathbb{R}^{d_1\times k},\quad\text{với }k\leq C-1$$

Ma trận chiếu toàn cục cuối cùng thỏa mãn:

$$W=\underbrace{W_{\mathrm{PCA}}}_{d\times d_1}\cdot\underbrace{W_{\mathrm{LDA}}}_{d_1\times k}\in\mathbb{R}^{d\times k}$$

Phương pháp này bảo toàn toàn bộ cấu trúc đại số và tính khả nghịch của bài toán trị riêng tổng quát trong mọi điều kiện dữ liệu thiếu hụt mẫu.