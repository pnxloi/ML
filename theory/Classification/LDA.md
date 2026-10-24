# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Tổng số lượng mẫu quan sát trong tập dữ liệu | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số chiều không gian đặc trưng ban đầu | Vô hướng | $$\mathbb{N}^*$$ |
| $$C$$ | Số lượng lớp phân loại rời rạc | Vô hướng | $$\mathbb{N}_{\geq 2}^*$$ |
| $$k$$ | Số chiều không gian con được chiếu xuống ($$k\leq\min(d,C-1)$$) | Vô hướng | $$\mathbb{N}^*$$ |
| $$N_c$$ | Số lượng mẫu thuộc lớp $$c\in\{1,\ldots,C\}$$ | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu quan sát toàn cục (Design Matrix) | $$N\times d$$ | $$\mathbb{R}^{N\times d}$$ |
| $$X_c$$ | Ma trận dữ liệu của riêng lớp $$c$$ | $$N_c\times d$$ | $$\mathbb{R}^{N_c\times d}$$ |
| $$\mu_c$$ | Vector kỳ vọng (trọng tâm) của lớp $$c$$ | $$d\times 1$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$\mu$$ | Vector kỳ vọng toàn cục của toàn bộ tập dữ liệu | $$d\times 1$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$S_W$$ | Ma trận tán xạ nội lớp (Within-class Scatter Matrix) | $$d\times d$$ | $$S_{++}^{d}$$ hoặc $$S_{+}^{d}$$ |
| $$S_B$$ | Ma trận tán xạ liên lớp (Between-class Scatter Matrix) | $$d\times d$$ | $$S_{+}^{d}$$ |
| $$S_T$$ | Ma trận tán xạ toàn phần (Total Scatter Matrix: $$S_T=S_W+S_B$$) | $$d\times d$$ | $$S_{+}^{d}$$ |
| $$\Sigma$$ | Ma trận hiệp phương sai gộp chung (Pooled Covariance Matrix) | $$d\times d$$ | $$S_{++}^{d}$$ |
| $$W$$ | Ma trận biến đổi chiếu (Projection Matrix) | $$d\times k$$ | $$\mathbb{R}^{d\times k}$$ |
| $$w$$ | Vector chiếu trong bài toán 2 lớp ($$C=2,k=1$$) | $$d\times 1$$ | $$\mathbb{R}^{d\times 1}$$ |
| $$Z$$ | Ma trận dữ liệu sau khi chiếu vào không gian con thấp chiều | $$N\times k$$ | $$\mathbb{R}^{N\times k}$$ |
| $$\delta_c(x)$$ | Hàm phân biệt tuyến tính (Linear Discriminant Function) cho lớp $$c$$ | Vô hướng | $$\mathbb{R}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

### Ma trận dữ liệu toàn cục $$X$$ và phân hoạch theo $$C$$ lớp con

$$X=\begin{bmatrix}X_1\\X_2\\\vdots\\X_C\end{bmatrix}\in\mathbb{R}^{N\times d},\qquad X_c=\begin{bmatrix}x_{c,1}^{T}\\x_{c,2}^{T}\\\vdots\\x_{c,N_c}^{T}\end{bmatrix}\in\mathbb{R}^{N_c\times d},\qquad \sum_{c=1}^{C}N_c=N$$

### Vector trọng tâm của từng lớp $$\mu_c$$ và trọng tâm toàn cục $$\mu$$

$$\mu_c=\frac{1}{N_c}X_c^T\mathbf{1}_{N_c}=\frac{1}{N_c}\sum_{i=1}^{N_c}x_{c,i}\in\mathbb{R}^{d\times1},\qquad \mu=\frac{1}{N}X^T\mathbf{1}_N=\frac{1}{N}\sum_{c=1}^{C}N_c\mu_c\in\mathbb{R}^{d\times1}$$

### Ma trận chiếu $$W$$ gồm $$k$$ vector cột trực giao tổng quát

$$W=\begin{bmatrix}w_1&w_2&\cdots&w_k\end{bmatrix}\in\mathbb{R}^{d\times k},\qquad w_j\in\mathbb{R}^{d\times1}$$

### Các ma trận tán xạ $$S_W,S_B\in\mathbb{R}^{d\times d}$$

$$S_W=\begin{bmatrix}s_{11}^{(w)}&\cdots&s_{1d}^{(w)}\\\vdots&\ddots&\vdots\\s_{d1}^{(w)}&\cdots&s_{dd}^{(w)}\end{bmatrix},\qquad S_B=\begin{bmatrix}s_{11}^{(b)}&\cdots&s_{1d}^{(b)}\\\vdots&\ddots&\vdots\\s_{d1}^{(b)}&\cdots&s_{dd}^{(b)}\end{bmatrix}$$

# 2. Quy trình tính toán (Forward Pass)

LDA vận hành dưới hai góc độ: Giảm chiều dữ liệu có giám sát (Supervised Dimensionality Reduction) và Bộ phân loại Bayes tuyến tính (Generative Linear Classifier).

## Phép chiếu giảm chiều (Dimensionality Reduction Pass)

Mỗi mẫu vector đặc trưng $$x\in\mathbb{R}^{d\times1}$$ được ánh xạ tuyến tính sang không gian tiềm ẩn $$k$$ chiều thông qua ma trận chiếu $$W$$:

$$z=W^Tx\in\mathbb{R}^{k\times1}$$

Trên toàn bộ ma trận dữ liệu $$X\in\mathbb{R}^{N\times d}$$:

$$Z=XW\in\mathbb{R}^{N\times k}$$

**Chiếu kích thước (Dimension Tracking):**

$$\underbrace{X}_{N\times d}\cdot\underbrace{W}_{d\times k}\longrightarrow (N\times k)$$

## Quy trình phân loại (Classification Pass via MAP)

Dưới giả thiết phân phối xác suất tạo sinh, vector mật độ điều kiện $$x\mid Y=c\sim\mathcal{N}(\mu_c,\Sigma)$$ với ma trận hiệp phương sai chung $$\Sigma$$. Phân loại một điểm mới $$x\in\mathbb{R}^{d\times1}$$ dựa trên nguyên tắc Cực đại Hậu nghiệm (MAP):

$$\hat{y}=\arg\max_{c\in\{1,\ldots,C\}}P(Y=c\mid x)=\arg\max_{c\in\{1,\ldots,C\}}\left[\ln P(x\mid Y=c)+\ln P(Y=c)\right]$$

### Khai triển hàm mật độ chuẩn đa biến

$$P(x\mid Y=c)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\left(-\frac{1}{2}(x-\mu_c)^T\Sigma^{-1}(x-\mu_c)\right)$$

Lấy logarit tự nhiên và triệt tiêu các số hạng hằng số độc lập với $$c$$ (như $$-\frac{d}{2}\ln(2\pi)-\frac{1}{2}\ln|\Sigma|$$):

$$\begin{aligned}\delta_c(x)&=-\frac{1}{2}(x-\mu_c)^T\Sigma^{-1}(x-\mu_c)+\ln\pi_c\\&=-\frac{1}{2}\left[x^T\Sigma^{-1}x-2\mu_c^T\Sigma^{-1}x+\mu_c^T\Sigma^{-1}\mu_c\right]+\ln\pi_c\end{aligned}$$

Do số hạng bậc hai $$x^T\Sigma^{-1}x$$ xuất hiện đồng nhất ở mọi lớp $$c$$, ta lược bỏ để thu được Hàm phân biệt tuyến tính (Linear Discriminant Function):

$$\begin{aligned}\delta_c(x)&=x^T\underbrace{\Sigma^{-1}\mu_c}_{w_c}+\underbrace{\left(-\frac{1}{2}\mu_c^T\Sigma^{-1}\mu_c+\ln\pi_c\right)}_{b_c}\\&=x^Tw_c+b_c\end{aligned}$$

### Chiếu kích thước các thành phần tham số

$$\underbrace{\Sigma^{-1}}_{d\times d}\cdot\underbrace{\mu_c}_{d\times1}\longrightarrow w_c\in\mathbb{R}^{d\times1}$$

$$-\frac{1}{2}\underbrace{\mu_c^T}_{1\times d}\cdot\underbrace{\Sigma^{-1}}_{d\times d}\cdot\underbrace{\mu_c}_{d\times1}+\underbrace{\ln\pi_c}_{1\times1}\longrightarrow b_c\in\mathbb{R}$$

$$\underbrace{x^T}_{1\times d}\cdot\underbrace{w_c}_{d\times1}+\underbrace{b_c}_{1\times1}\longrightarrow\delta_c(x)\in\mathbb{R}$$

### Quy tắc quyết định phân lớp

$$\hat{y}=\arg\max_{c\in\{1,\ldots,C\}}\delta_c(x)$$

## Ý nghĩa toán học và hình học

**Khoảng cách Mahalanobis:** Hàm phân biệt bản chất là đo bình phương khoảng cách Mahalanobis từ điểm $$x$$ tới tâm cụm $$\mu_c$$ theo metric xác định bởi $$\Sigma^{-1}$$:

$$D_M^2(x,\mu_c)=(x-\mu_c)^T\Sigma^{-1}(x-\mu_c)$$

**Siêu phẳng quyết định:** Ranh giới giữa hai lớp bất kỳ $$c$$ và $$k$$ là tập mức mà tại đó $$\delta_c(x)=\delta_k(x)$$:

$$x^T(w_c-w_k)+(b_c-b_k)=0$$

Đây là một siêu phẳng tuyến tính có vector pháp tuyến $$n_{ck}=\Sigma^{-1}(\mu_c-\mu_k)$$. Ma trận $$\Sigma^{-1}$$ bẻ cong không gian Euclid để hiệu chỉnh tương quan và phương sai giữa các chiều đặc trưng trước khi thực hiện phép chiếu trực giao.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Bản chất của Ma trận Tán xạ (Scatter Matrices)

### Ma trận tán xạ nội lớp (Within-class Scatter Matrix $$S_W$$)

Biểu diễn mức độ phân tán của các điểm dữ liệu xung quanh trọng tâm của chính lớp chứa nó.

$$S_W=\sum_{c=1}^{C}S_c=\sum_{c=1}^{C}\sum_{i=1}^{N_c}(x_{c,i}-\mu_c)(x_{c,i}-\mu_c)^T$$

Mối liên hệ với ma trận hiệp phương sai mẫu của từng lớp $$\Sigma_c=\frac{1}{N_c-1}S_c$$:

$$S_W=\sum_{c=1}^{C}(N_c-1)\Sigma_c=(N-C)\Sigma$$

với $$\Sigma$$ là ước lượng không chệch của ma trận hiệp phương sai gộp.

### Ma trận tán xạ liên lớp (Between-class Scatter Matrix $$S_B$$)

Biểu diễn mức độ phân tán của trọng tâm các lớp xung quanh trọng tâm toàn cục $$\mu$$.

$$S_B=\sum_{c=1}^{C}N_c(\mu_c-\mu)(\mu_c-\mu)^T$$

Đối với bài toán 2 lớp ($$C=2$$), sử dụng đẳng thức $$N_1(\mu_1-\mu)=-N_2(\mu_2-\mu)=\frac{N_1N_2}{N}(\mu_1-\mu_2)$$, ma trận $$S_B$$ rút gọn về dạng tích ngoài bậc 1:

$$S_B=\frac{N_1N_2}{N}(\mu_1-\mu_2)(\mu_1-\mu_2)^T$$

### Bảo toàn Tán xạ Toàn phần (Total Scatter Decomposition)

$$S_T=\sum_{i=1}^{N}(x_i-\mu)(x_i-\mu)^T=S_W+S_B$$

## Thiết lập Tiêu chuẩn Fisher (Fisher's Criterion)

### Trường hợp 1 chiều ($$k=1,C=2$$)

Chiếu dữ liệu lên đường thẳng định hướng bởi vector $$w\in\mathbb{R}^{d\times1}$$: $$y=w^Tx$$.

**Khoảng cách giữa hai tâm cụm sau khi chiếu:**

$$|\tilde{\mu}_1-\tilde{\mu}_2|^2=(w^T\mu_1-w^T\mu_2)^2=w^T(\mu_1-\mu_2)(\mu_1-\mu_2)^Tw\propto w^TS_Bw$$

**Tổng phương sai nội lớp sau khi chiếu:**

$$\tilde{s}_1^2+\tilde{s}_2^2=\sum_{i\in C_1}(w^Tx_i-w^T\mu_1)^2+\sum_{i\in C_2}(w^Tx_i-w^T\mu_2)^2=w^TS_Ww$$

Fisher đề xuất hàm mục tiêu cực đại hóa tỷ số giữa phương sai liên lớp và phương sai nội lớp trên trục chiếu:

$$J(w)=\frac{|\tilde{\mu}_1-\tilde{\mu}_2|^2}{\tilde{s}_1^2+\tilde{s}_2^2}=\frac{w^TS_Bw}{w^TS_Ww}$$

Đây chính là Tỷ số Rayleigh tổng quát (Generalized Rayleigh Quotient).

### Trường hợp nhiều chiều ($$C>2,k>1$$)

Khi chiếu xuống không gian $$k$$ chiều qua ma trận $$W\in\mathbb{R}^{d\times k}$$, các ma trận tán xạ biến đổi thành:

$$S_B^{(Z)}=W^TS_BW\in\mathbb{R}^{k\times k},\qquad S_W^{(Z)}=W^TS_WW\in\mathbb{R}^{k\times k}$$

Để biến đổi ma trận tán xạ thành đại lượng vô hướng phản ánh thể tích elip phân tán trong không gian $$k$$ chiều, ta sử dụng định thức (Determinant - thước đo thể tích vi phân):

$$J(W)=\frac{|W^TS_BW|}{|W^TS_WW|}=\det\left((W^TS_WW)^{-1}(W^TS_BW)\right)$$

### 1. Dạng tổng đại số

$$J(w)=\frac{\sum_{c=1}^{C}\sum_{i=1}^{N_c}\left(w^T(x_{c,i}-\mu_c)\right)^2}{\sum_{c=1}^{C}N_c\left(w^T(\mu_c-\mu)\right)^2}$$

### 2. Dạng vector hóa ma trận

$$J(W)=\frac{\det(W^TS_BW)}{\det(W^TS_WW)}$$

**Kiểm tra kích thước vô hướng:**

$$\underbrace{W^T}_{k\times d}\cdot\underbrace{S_B}_{d\times d}\cdot\underbrace{W}_{d\times k}\in\mathbb{R}^{k\times k}\implies\det(W^TS_BW)\in\mathbb{R}$$

Tương tự $$\det(W^TS_WW)\in\mathbb{R}$$. Do đó $$J(W)\in\mathbb{R}_+$$.

# 4. Cơ chế Học & Tối ưu hóa (Generalized Eigenvalue Problem & Closed-form Solution)

## Tối ưu hóa Tỷ số Rayleigh cho $$C=2$$ ($$k=1$$)

Hàm mục tiêu:

$$\max_{w\neq0}J(w)=\frac{w^TS_Bw}{w^TS_Ww}$$

Do $$J(\alpha w)=J(w)$$ với mọi hằng số vô hướng $$\alpha\neq0$$ (tính bất biến tỷ lệ), ta cố định mẫu số bằng cách đặt ràng buộc:

$$\min_w -w^TS_Bw\qquad\text{sao cho}\qquad w^TS_Ww=1$$

Thiết lập hàm mục tiêu Lagrange với nhân tử $$\lambda\in\mathbb{R}$$:

$$L(w,\lambda)=w^TS_Bw-\lambda(w^TS_Ww-1)$$

Lấy vi phân ma trận theo vector $$w$$:

$$\nabla_wL=\frac{\partial}{\partial w}(w^TS_Bw-\lambda w^TS_Ww+\lambda)=2S_Bw-2\lambda S_Ww$$

Cho đạo hàm triệt tiêu bằng vector $$0$$:

$$2S_Bw-2\lambda S_Ww=0\iff S_Bw=\lambda S_Ww$$

Đây là Bài toán Trị riêng Tổng quát (Generalized Eigenvalue Problem).

Giả sử $$S_W$$ khả nghịch ($$S_W^{-1}$$ tồn tại), nhân hai vế với $$S_W^{-1}$$:

$$S_W^{-1}S_Bw=\lambda w$$

Với $$C=2$$, vector $$S_Bw$$ có dạng:

$$S_Bw=\frac{N_1N_2}{N}(\mu_1-\mu_2)\underbrace{[(\mu_1-\mu_2)^Tw]}_{\text{vô hướng}}=\beta'(\mu_1-\mu_2)$$

Thay vào phương trình trị riêng:

$$S_W^{-1}\left(\beta'(\mu_1-\mu_2)\right)=\lambda w\implies w=\frac{\beta'}{\lambda}S_W^{-1}(\mu_1-\mu_2)$$

Vì độ dài của vector $$w$$ không ảnh hưởng đến tỷ số phương sai trên trục chiếu (chỉ hướng của $$w$$ quyết định phép chiếu), ta chuẩn hóa bỏ qua hệ số vô hướng $$\frac{\beta'}{\lambda}$$, thu được Nghiệm đóng giải tích (Closed-form Solution):

$$w^*=S_W^{-1}(\mu_1-\mu_2)$$

### Kiểm tra tính tương thích kích thước (Dimension Matching)

$$\underbrace{S_W^{-1}}_{d\times d}\cdot\underbrace{(\mu_1-\mu_2)}_{d\times1}=(d\times1)\equiv\mathrm{shape}(w)$$

## Tối ưu hóa Đa chiều ($$C>2,k>1$$)

Bài toán tối ưu hóa tổng quát:

$$\max_{W\in\mathbb{R}^{d\times k}}\frac{\det(W^TS_BW)}{\det(W^TS_WW)}$$

Tương đương bài toán tối ưu có ràng buộc ma trận:

$$\max_W\operatorname{tr}(W^TS_BW)\qquad\text{sao cho}\qquad W^TS_WW=I_k$$

Hàm Lagrange ma trận với ma trận nhân tử đối xứng $$\Lambda\in\mathbb{R}^{k\times k}$$:

$$L(W,\Lambda)=\operatorname{tr}(W^TS_BW)-\operatorname{tr}\left(\Lambda(W^TS_WW-I_k)\right)$$

Lấy vi phân ma trận theo $$W$$ (sử dụng công thức $$\frac{\partial\operatorname{tr}(W^TAW)}{\partial W}=2AW$$ với ma trận $$A$$ đối xứng):

$$\nabla_WL=2S_BW-2S_WW\Lambda=0$$

$$S_BW=S_WW\Lambda$$

Chuyển đổi qua phép chéo hóa ma trận đối xứng $$\Lambda=VDV^T$$, phương trình tương đương với hệ $$k$$ phương trình trị riêng tổng quát decoupled:

$$S_W^{-1}S_Bw_j=\lambda_jw_j,\qquad\forall j=1,\ldots,k$$

### Thuật toán tìm Nghiệm đóng

Tính tích ma trận:

$$A=S_W^{-1}S_B\in\mathbb{R}^{d\times d}$$

Thực hiện phân rã phổ (Eigendecomposition) của ma trận $$A$$:

$$Av_j=\lambda_jv_j,\qquad\text{với}\qquad\lambda_1\geq\lambda_2\geq\cdots\geq\lambda_d$$

Chọn $$k$$ vector riêng ứng với $$k$$ giá trị riêng lớn nhất để tạo thành ma trận nghiệm đóng $$W^*$$:

$$W^*=\begin{bmatrix}v_1&v_2&\cdots&v_k\end{bmatrix}\in\mathbb{R}^{d\times k}$$

### Kiểm tra tính tương thích kích thước

$$W^*=\begin{bmatrix}\underbrace{v_1}_{d\times1}&\cdots&\underbrace{v_k}_{d\times1}\end{bmatrix}=(d\times k)\equiv\mathrm{shape}(W)$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Hạng của Ma trận Tán xạ Liên lớp và Giới hạn Chiều không gian Con

Ma trận tán xạ liên lớp $$S_B$$ được định nghĩa:

$$S_B=\sum_{c=1}^{C}N_c(\mu_c-\mu)(\mu_c-\mu)^T$$

Đại lượng $$\mu_c-\mu$$ là các vector chênh lệch nằm trong không gian $$\mathbb{R}^d$$.

Do ràng buộc bảo toàn trọng tâm:

$$\sum_{c=1}^{C}N_c(\mu_c-\mu)=\sum_{c=1}^{C}N_c\mu_c-\mu\sum_{c=1}^{C}N_c=N\mu-N\mu=0$$

Tồn tại một liên hệ tuyến tính phụ thuộc giữa $$C$$ vector này. Do đó, tập hợp các vector $$\{\mu_c-\mu\}_{c=1}^{C}$$ chỉ có tối đa $$C-1$$ vector độc lập tuyến tính.

Ma trận $$S_B$$ là tổng của $$C$$ ma trận có hạng bằng 1. Theo bất đẳng thức hạng của tổng ma trận:

$$\operatorname{rank}(S_B)\leq\min(d,C-1)$$

**Hệ quả đại số:** Ma trận $$S_W^{-1}S_B$$ chỉ có tối đa $$C-1$$ giá trị riêng khác không ($$\lambda_j>0$$). Toàn bộ các giá trị riêng còn lại từ vị trí thứ $$C$$ đến $$d$$ đều triệt tiêu tuyệt đối ($$\lambda_j=0,\forall j\geq C$$).

**Hạn chế số chiều:** Kích thước không gian con chiếu tối đa $$k$$ của LDA bị chặn trên bởi:

$$k\leq C-1$$

Ví dụ: Với bài toán phân loại 2 lớp ($$C=2$$), LDA chỉ có thể chiếu dữ liệu xuống duy nhất một đường thẳng ($$k=1$$), bất kể số chiều gốc $$d$$ lớn đến mức nào.

## Vấn đề Mẫu Nhỏ (Small Sample Size Problem) & Tính Suy Biến của $$S_W$$

Ma trận tán xạ nội lớp $$S_W$$ là tổng của các tích ngoài dạng ma trận:

$$S_W=\sum_{c=1}^{C}X_c^T\left(I_{N_c}-\frac{1}{N_c}\mathbf{1}_{N_c}\mathbf{1}_{N_c}^T\right)X_c$$

Hạng cực đại của $$S_W$$ bị chặn bởi số bậc tự do của dữ liệu trừ đi số lớp:

$$\operatorname{rank}(S_W)\leq\sum_{c=1}^{C}(N_c-1)=N-C$$

Khi $$N<d+C$$ (đặc biệt trong bối cảnh dữ liệu số chiều cao $$d\gg N$$):

$$\operatorname{rank}(S_W)\leq N-C<d$$

Ma trận $$S_W\in\mathbb{R}^{d\times d}$$ bị khuyết hạng (Rank-deficient), đồng nghĩa với việc tồn tại ít nhất $$d-N+C$$ giá trị riêng bằng $$0$$.

**Hậu quả giải tích:** $$S_W$$ không khả nghịch ($$S_W^{-1}$$ không tồn tại). Nghiệm đóng $$S_W^{-1}S_B$$ bị sụp đổ hoàn toàn do phép chia ma trận suy biến.

**Biện pháp khắc phục bằng Giải tích Ma trận (Regularized LDA / Friedman's RDA):**

Bổ sung số hạng điều chuẩn Tikhonov dọc theo đường chéo chính:

$$S_{W,\mathrm{reg}}=S_W+\gamma I_d,\qquad\gamma>0$$

Khi đó, mọi giá trị riêng của $$S_{W,\mathrm{reg}}$$ bị chặn dưới bởi $$\gamma$$:

$$\lambda_{\min}(S_{W,\mathrm{reg}})\geq\gamma>0\implies S_{W,\mathrm{reg}}\succ0$$

Ma trận trở nên xác định dương nghiêm ngặt và luôn khả nghịch, ổn định hóa nghiệm số.

## So sánh Hình học Đại số: LDA vs. PCA

| Tiêu chí | Principal Component Analysis (PCA) | Linear Discriminant Analysis (LDA) |
|---|---|---|
| Bản chất học | Không giám sát (Unsupervised) | Có giám sát (Supervised) |
| Mục tiêu tối ưu | Tối đa hóa phương sai toàn cục: $$\max_W\operatorname{tr}(W^TS_TW)$$ | Tối đa hóa tỷ số tán xạ: $$\max_W\frac{\|W^TS_BW\|}{\|W^TS_WW\|}$$ |
| Phương trình đặc trưng | Bài toán trị riêng chuẩn: $$S_Tw=\lambda w$$ | Bài toán trị riêng tổng quát: $$S_Bw=\lambda S_Ww$$ |
| Xử lý nhãn | Bỏ qua hoàn toàn cấu trúc lớp | Sử dụng nhãn để phân tách các tâm cụm |
| Giới hạn số chiều $$k$$ | $$k\leq\min(N-1,d)$$ | $$k\leq\min(d,C-1)$$ |
| Hình thái chiếu | Có thể chiếu đè các lớp lên nhau nếu phương sai tổng thể bị chi phối bởi nhiễu liên cụm | Nén chặt các điểm cùng lớp đồng thời kéo giãn khoảng cách giữa các lớp khác nhau |

## Sự tương đương giữa LDA và Bình phương Tối thiểu Thông thường (OLS Equivalence)

Đối với bài toán 2 lớp ($$C=2$$), hồi quy tuyến tính OLS với vector nhãn mã hóa chuẩn xác sẽ cho ra vector trọng số có hướng trùng khớp hoàn toàn với LDA.

Gán vector nhãn $$Y\in\mathbb{R}^{N\times1}$$ với các giá trị đối xứng theo kích thước lớp:

$$y_i=\begin{cases}+\frac{N_1}{N}&\text{nếu }x_i\in C_1\\-\frac{N_2}{N}&\text{nếu }x_i\in C_2\end{cases}$$

Hàm mất mát bình phương tối thiểu có hệ số chệch:

$$\min_{w,b}\|Xw+b\mathbf{1}_N-Y\|_2^2$$

Triệt tiêu đạo hàm theo $$b$$ cho kết quả $$b^*=-\mu^Tw$$. Thay trở lại và giải nghiệm đạo hàm theo $$w$$:

$$w_{\mathrm{OLS}}=(X^TX-N\mu\mu^T)^{-1}X^TY=S_T^{-1}X^TY$$

Biến đổi số hạng $$X^TY$$:

$$X^TY=\sum_{i\in C_1}\frac{N_1}{N}x_i-\sum_{i\in C_2}\frac{N_2}{N}x_i=N(\mu_1-\mu_2)$$

Do $$S_T=S_W+S_B$$ và $$S_B\propto(\mu_1-\mu_2)(\mu_1-\mu_2)^T$$, áp dụng Bổ đề Đảo ngược Ma trận Sherman-Morrison:

$$S_T^{-1}(\mu_1-\mu_2)=\alpha\cdot S_W^{-1}(\mu_1-\mu_2),\qquad\alpha\in\mathbb{R}_+$$

Do đó:

$$w_{\mathrm{OLS}}\propto w_{\mathrm{LDA}}^*$$

Vector nghiệm của hồi quy OLS cùng phương với vector nghiệm tối ưu Fisher của LDA. Điều này chứng minh mối liên kết đại số nội tại giữa bài toán cực tiểu hóa bình phương phần dư và bài toán tối đa hóa tỷ số tán xạ phân biệt.