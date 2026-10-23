# Lasso Regression (Hồi quy Lasso)

Hồi quy Lasso (Lasso Regression — Least Absolute Shrinkage and Selection Operator) là phương pháp hồi quy tuyến tính sử dụng Chính quy hóa $$L_1$$ ($$L_1$$ Regularization). Điểm khác biệt cốt lõi nhất so với Ridge Regression ($$L_2$$) là thay vì chỉ ép các trọng số nhỏ dần về gần $$0$$, Lasso có khả năng triệt tiêu chính xác các trọng số của những đặc trưng kém quan trọng về đúng bằng $$0$$ ($$w_j=0$$), từ đó tạo ra nghiệm thưa (Sparsity) và tự động thực hiện Lựa chọn đặc trưng (Feature Selection).

Dưới đây là toàn bộ giải phẫu toán học về ma trận, nguồn gốc công thức, đạo hàm dưới (Subgradient), thuật toán tối ưu Coordinate Descent và chứng minh tại sao $$L_1$$ lại tạo ra tính thưa.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

Giống như Ridge Regression, nguyên tắc bất di bất dịch là chỉ phạt vector trọng số $$W$$, không phạt hệ số chệch $$b$$.

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| $$X$$ | Ma trận đặc trưng đầu vào | $$N\times d$$ | $$N$$ mẫu (hàng), $$d$$ đặc trưng (cột). Ký hiệu cột đặc trưng thứ $$j$$ là $$X_{:,j}\in\mathbb{R}^{N\times1}$$. |
| $$Y,\hat{Y}$$ | Vector nhãn thực tế & dự đoán | $$N\times1$$ | Cột chứa $$N$$ giá trị mục tiêu / dự đoán. |
| $$W$$ | Vector trọng số (Weights) | $$d\times1$$ | $$W=[w_1,w_2,\dots,w_d]^T$$ — tham số chịu phạt chuẩn $$L_1$$. |
| $$b$$ | Hệ số chệch (Bias / Intercept) | $$1\times1$$ | Hằng số tự do, không chịu phạt $$L_1$$. |
| $$\lambda$$ | Hệ số chính quy hóa $$L_1$$ | $$1\times1$$ | Số thực không âm ($$\lambda\geq0$$), kiểm soát độ thưa (sparsity) của $$W$$. |
| $$\mathrm{sign}(W)$$ | Vector dấu của trọng số | $$d\times1$$ | Áp dụng hàm dấu $$\mathrm{sign}(w_j)$$ lên từng phần tử của $$W$$: nhận giá trị $$+1$$ nếu $$w_j>0$$, $$-1$$ nếu $$w_j<0$$, và $$[-1,1]$$ nếu $$w_j=0$$. |

Hình thái chi tiết của chuẩn $$L_1$$ trên vector $$W$$:

$$
\|W\|_1=\sum_{j=1}^{d}|w_j|=|w_1|+|w_2|+\dots+|w_d|=\mathrm{sign}(W)^TW
$$

Chiếu kích thước: $$\mathrm{sign}(W)^T$$ có kích thước $$(1\times d)$$ nhân với $$W$$ kích thước $$(d\times1)\rightarrow(1\times1)$$ (một số thực không âm).

## 2. Quy trình tính toán (Forward Pass)

Bước tính dự đoán đầu ra vẫn hoàn toàn là phép nhân ma trận tuyến tính:

$$
\hat{Y}=XW+b
$$

Chiếu kích thước: $$(N\times d)\cdot(d\times1)+(1\times1)_{\text{broadcast}}\rightarrow(N\times1)$$.

**Tác động của Sparsity trong bước Forward:** Khi quá trình huấn luyện kết thúc, giả sử trong $$d$$ trọng số của $$W$$ có $$k$$ trọng số bị triệt tiêu về $$0$$ ($$w_j=0$$). Khi nhân $$XW$$, toàn bộ các cột đặc trưng $$X_{:,j}$$ tương ứng với $$w_j=0$$ sẽ bị nhân với $$0$$ và loại bỏ hoàn toàn khỏi phương trình dự đoán. Mô hình chỉ còn sử dụng $$(d-k)$$ đặc trưng thực sự có ích $$\rightarrow$$ đây chính là cơ chế Lựa chọn đặc trưng tự động (Automatic Feature Selection).

## 3. Hàm mục tiêu (Objective Function) & Nguồn gốc Công thức

### 3.1. Biểu thức Hàm mục tiêu

Hàm mục tiêu của Lasso Regression kết hợp hàm mất mát bình phương trung bình (MSE) và thành phần phạt chuẩn $$L_1$$ ($$L_1$$-norm):

$$
J(W,b)=\underbrace{\frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2}_{\text{MSE Loss}}+\underbrace{\frac{\lambda}{N}\sum_{j=1}^{d}|w_j|}_{L_1\text{ Regularization Penalty}}
$$

(Lưu ý: Khác với Ridge dùng $$\frac{\lambda}{2N}w_j^2$$ có số $$2$$ ở mẫu để triệt tiêu với số mũ $$2$$ khi đạo hàm, chuẩn $$L_1$$ là bậc nhất $$|w_j|$$ nên thường viết là $$\frac{\lambda}{N}$$ hoặc $$\lambda$$).

**Biểu diễn dưới dạng Ma trận:**

$$
J(W,b)=\frac{1}{2N}(XW+b-Y)^T(XW+b-Y)+\frac{\lambda}{N}\|W\|_1
$$

### 3.2. Nguồn gốc của Công thức $$L_1$$ Regularization ở đâu ra?

Tương tự như Ridge, công thức của Lasso bắt nguồn từ 2 nền tảng toán học:

#### Nguồn gốc 1: Tối ưu hóa có Ràng buộc trong Hình học chuẩn $$L_1$$ (Constrained Optimization)

Ta muốn tìm $$W,b$$ làm cực tiểu hóa sai số MSE nhưng khống chế tổng giá trị tuyệt đối của các trọng số nằm trong một khối đa diện (Hyper-diamond / Cross-polytope) bán kính $$C$$:

$$
\min_{W,b}\frac{1}{2N}\|XW+b-Y\|_2^2\quad\text{thỏa mãn:}\quad\|W\|_1=\sum_{j=1}^{d}|w_j|\leq C
$$

Áp dụng điều kiện Karush-Kuhn-Tucker (KKT) và nhân tử Lagrange $$\lambda\geq0$$, bài toán tương đương với việc cực tiểu hóa hàm mục tiêu không ràng buộc:

$$
\mathcal{L}(W,b,\lambda)=\frac{1}{2N}(XW+b-Y)^T(XW+b-Y)+\frac{\lambda}{N}(\|W\|_1-C)
$$

Bỏ hằng số $$-\frac{\lambda}{N}C$$, ta thu được hàm mục tiêu của Lasso.

#### Nguồn gốc 2: Ước lượng Hậu nghiệm Cực đại (MAP) với Tiên nghiệm Laplace (Laplace Prior)

Trong thống kê Bayes:

Nếu Ridge giả định các trọng số $$w_j$$ tuân theo phân phối chuẩn Gaussian $$\mathcal{N}(0,\tau^2)$$ (đỉnh tròn, thoải dần),

Thì Lasso giả định các trọng số $$w_j$$ độc lập và tuân theo Phân phối Laplace (Double Exponential Distribution) với kỳ vọng $$0$$ và tham số tỷ lệ $$b_{\text{scale}}=\tau$$:

$$
P(w_j)=\frac{1}{2\tau}\exp\left(-\frac{|w_j|}{\tau}\right)\implies P(W)=\prod_{j=1}^{d}P(w_j)=\left(\frac{1}{2\tau}\right)^d\exp\left(-\frac{\|W\|_1}{\tau}\right)
$$

**Bản chất của Phân phối Laplace:** Đồ thị hàm mật độ Laplace có đỉnh nhọn hoắt tại đúng điểm $$w_j=0$$ và phần đuôi dày hơn Gaussian. Điều này thể hiện niềm tin tiên nghiệm rằng: "Phần lớn các đặc trưng là vô dụng (trọng số tập trung dày đặc ngay tại điểm 0), chỉ có một vài đặc trưng thực sự quan trọng mới mang giá trị khác 0".

Kết hợp với hàm Likelihood nhiễu Gaussian $$P(Y\mid X,W)\sim\mathcal{N}(XW+b,\sigma^2I_N)$$, lấy $$-\ln$$ xác suất hậu nghiệm $$P(W\mid Y,X)\propto P(Y\mid X,W)P(W)$$:

$$
-\ln P(W\mid Y,X)=\frac{1}{2\sigma^2}(XW+b-Y)^T(XW+b-Y)+\frac{1}{\tau}\|W\|_1+\text{const}
$$

Nhân hai vế với $$\frac{\sigma^2}{N}$$ và đặt $$\frac{\lambda}{N}=\frac{\sigma^2}{N\tau}$$ (tức $$\lambda=\frac{\sigma^2}{\tau}$$), ta thu được chính xác hàm mục tiêu của Lasso Regression!

## 4. Tại sao Lasso không có Nghiệm đóng và Học như thế nào?

Trong Ridge Regression, hàm phạt $$W^TW=\sum w_j^2$$ khả vi trơn tru tại mọi điểm nên ta lấy đạo hàm bằng $$0$$ và rút ra được nghiệm đóng $$\bar{W}=(\bar{X}^T\bar{X}+\lambda\tilde{I})^{-1}\bar{X}^TY$$.

Ngược lại, trong Lasso Regression, hàm giá trị tuyệt đối $$|w_j|$$ có dạng chữ V bị gãy khúc tại điểm $$w_j=0$$, tức là không có đạo hàm thông thường tại $$w_j=0$$. Vì phương trình chứa dấu trị tuyệt đối phi tuyến nên Lasso KHÔNG có công thức nghiệm đóng tổng quát dưới dạng nhân nghịch đảo ma trận.

Để mô hình học được, ta có 2 cơ chế toán học:

### Cơ chế 1: Học bằng Subgradient Descent (Đạo hàm dưới trên Ma trận)

Trong giải tích lồi, khi một hàm lồi không khả vi tại một điểm nhọn, ta thay khái niệm đạo hàm bằng Tập đạo hàm dưới (Subdifferential / Subgradient) ký hiệu là $$\partial |w_j|$$:

Nếu $$w_j>0$$: $$|w_j|=w_j\implies$$ đạo hàm là $$+1$$.

Nếu $$w_j<0$$: $$|w_j|=-w_j\implies$$ đạo hàm là $$-1$$.

Nếu $$w_j=0$$: Hệ số góc của mọi đường thẳng tựa bên dưới đỉnh chữ V tại $$0$$ có thể nhận bất kỳ giá trị nào trong đoạn $$[-1,1]$$.

$$
\partial |w_j|=\begin{cases}+1 & \text{nếu }w_j>0\\-1 & \text{nếu }w_j<0\\[-1,1] & \text{nếu }w_j=0\end{cases}
$$

Trong lập trình ma trận (Subgradient Descent), ta dùng hàm $$\mathrm{sign}(W)\in\mathbb{R}^{d\times1}$$ (với quy ước $$\mathrm{sign}(0)=0\in[-1,1]$$):

**Đạo hàm dưới theo $$W$$:**

$$
\frac{\partial J}{\partial W}=\underbrace{\frac{1}{N}X^T(\hat{Y}-Y)}_{(d\times1)}+\underbrace{\frac{\lambda}{N}\mathrm{sign}(W)}_{(d\times1)}
$$

Kiểm tra kích thước: $$(d\times N)\cdot(N\times1)+(d\times1)\rightarrow(d\times1)$$. Khớp tuyệt đối với $$W$$!

**Đạo hàm theo $$b$$:**

$$
\frac{\partial J}{\partial b}=\frac{1}{N}\mathbf{1}_{1\times N}^T(\hat{Y}-Y)=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)\quad\in\mathbb{R}^{1\times1}
$$

**Cập nhật tham số:**

$$
W\leftarrow W-\alpha\left(\frac{1}{N}X^T(\hat{Y}-Y)+\frac{\lambda}{N}\mathrm{sign}(W)\right)
$$

**So sánh bản chất bước cập nhật giữa Ridge và Lasso:**

**Ridge ($$L_2$$):** Lực kéo về $$0$$ là $$-\alpha\frac{\lambda}{N}W$$ $$\rightarrow$$ Khi $$w_j$$ càng tiến gần $$0$$, lực kéo này càng yếu đi (tỷ lệ thuận với $$w_j$$), nên $$w_j$$ chỉ tiệm cận $$0$$ (ví dụ $$0.0001$$) chứ không bao giờ chạm tới $$0$$.

**Lasso ($$L_1$$):** Lực kéo về $$0$$ là $$-\alpha\frac{\lambda}{N}\mathrm{sign}(W)$$ $$\rightarrow$$ Đây là một lực kéo hằng số không đổi (bằng đúng $$\pm\frac{\alpha\lambda}{N}$$) bất kể $$w_j$$ đang lớn bằng $$100$$ hay nhỏ bằng $$0.001$$! Do đó, khi $$w_j$$ nhỏ dần, lực kéo hằng số này đẩy $$w_j$$ đâm xuyên thẳng về $$0$$.

### Cơ chế 2: Thuật toán Tối ưu Tọa độ & Toán tử Ngưỡng mềm (Coordinate Descent & Soft-Thresholding) — Chứng minh Toán học của Sparsity

Đây là phần quan trọng nhất để hiểu tại sao một trọng số $$w_j$$ lại bằng đúng số $$0$$ tuyệt đối. Thay vì cập nhật toàn bộ vector $$W$$ cùng lúc bằng Gradient Descent (vốn dễ bị nhảy qua nhảy lại quanh điểm $$0$$ do đạo hàm đổi dấu đột ngột từ $$+1$$ sang $$-1$$), thuật toán chuẩn cho Lasso là Coordinate Descent: Tại mỗi bước, ta cố định tất cả các trọng số khác $$w_{k\neq j}$$ và hệ số $$b$$, chỉ giải bài toán tối ưu hóa chính xác theo duy nhất 1 trọng số $$w_j$$.

**Bước chứng minh công thức nghiệm của từng trọng số $$w_j$$:**

**Tách riêng đặc trưng thứ $$j$$ ra khỏi dự đoán $$\hat{y}_i$$:**

Ta viết lại dự đoán của mẫu thứ $$i$$:

$$
\hat{y}_i=b+\sum_{k=1}^{d}x_{ik}w_k=b+\sum_{k\neq j}x_{ik}w_k+x_{ij}w_j
$$

Gọi phần dư bộ phận (Partial Residual) khi chưa có mặt đặc trưng thứ $$j$$ là:

$$
r_i^{(-j)}=y_i-\left(b+\sum_{k\neq j}x_{ik}w_k\right)
$$

Dưới dạng vector kích thước $$(N\times1)$$:

$$
R^{(-j)}=Y-\left(b+X_{:,-j}W_{-j}\right)\quad\in\mathbb{R}^{N\times1}
$$

Khi đó sai số của mẫu $$i$$ là: $$\hat{y}_i-y_i=x_{ij}w_j-r_i^{(-j)}$$.

Viết lại hàm mục tiêu $$J(w_j)$$ theo duy nhất biến $$w_j$$:

$$
J(w_j)=\frac{1}{2N}\sum_{i=1}^{N}\left(x_{ij}w_j-r_i^{(-j)}\right)^2+\frac{\lambda}{N}|w_j|+\text{const}
$$

**Lấy đạo hàm dưới (Subgradient) theo $$w_j$$ và cho chứa điểm $$0$$:**

Đạo hàm của phần MSE theo $$w_j$$ là:

$$
\frac{\partial}{\partial w_j}\left[\frac{1}{2N}\sum_{i=1}^{N}\left(x_{ij}w_j-r_i^{(-j)}\right)^2\right]=\frac{1}{N}\sum_{i=1}^{N}x_{ij}\left(x_{ij}w_j-r_i^{(-j)}\right)=\underbrace{\left(\frac{1}{N}\sum_{i=1}^{N}x_{ij}^2\right)}_{z_j}w_j-\underbrace{\left(\frac{1}{N}\sum_{i=1}^{N}x_{ij}r_i^{(-j)}\right)}_{\rho_j}
$$

Để gọn, ta ký hiệu dưới dạng tích vô hướng hai vector cột kích thước $$(N\times1)$$:

$$
z_j=\frac{1}{N}X_{:,j}^TX_{:,j}=\frac{1}{N}\|X_{:,j}\|_2^2>0
$$

Trung bình bình phương độ lớn của cột đặc trưng $$j$$ (nếu dữ liệu đã chuẩn hóa phương sai bằng $$1$$ thì $$z_j=1$$). Kích thước: $$(1\times N)\cdot(N\times1)\rightarrow(1\times1)$$.

$$
\rho_j=\frac{1}{N}X_{:,j}^TR^{(-j)}
$$

Độ tương quan (hiệp phương sai) giữa cột đặc trưng thứ $$j$$ và phần dư chưa giải thích được $$R^{(-j)}$$. Kích thước: $$(1\times N)\cdot(N\times1)\rightarrow(1\times1)$$. (Lưu ý: Nếu không có phạt $$L_1$$ tức $$\lambda=0$$, nghiệm OLS bình thường sẽ là $$w_j=\frac{\rho_j}{z_j}$$).

**Phương trình điều kiện tối ưu KKT ($$0\in\partial J(w_j)$$) trở thành:**

$$
z_jw_j-\rho_j+\frac{\lambda}{N}\cdot\partial|w_j|\ni0\iff z_jw_j=\rho_j-\frac{\lambda}{N}\cdot\partial|w_j|
$$

**Giải biện luận 3 trường hợp của $$\rho_j$$ (Nguồn gốc của toán tử Soft-Thresholding):**

**Trường hợp 1: Tương quan dương rất mạnh ($$\rho_j>\frac{\lambda}{N}$$):**

Để vế phải dương và khớp dấu, $$w_j$$ bắt buộc phải dương ($$w_j>0\implies\partial|w_j|=+1$$).

$$
z_jw_j=\rho_j-\frac{\lambda}{N}\implies w_j=\frac{\rho_j-\frac{\lambda}{N}}{z_j}
$$

**Trường hợp 2: Tương quan âm rất mạnh ($$\rho_j<-\frac{\lambda}{N}$$):**

Để vế phải âm và khớp dấu, $$w_j$$ bắt buộc phải âm ($$w_j<0\implies\partial|w_j|=-1$$).

$$
z_jw_j=\rho_j-\frac{\lambda}{N}(-1)=\rho_j+\frac{\lambda}{N}\implies w_j=\frac{\rho_j+\frac{\lambda}{N}}{z_j}
$$

**Trường hợp 3 (Quan trọng nhất): Tương quan yếu, nằm trong vùng chết ($$-\frac{\lambda}{N}\leq\rho_j\leq\frac{\lambda}{N}$$):**

Nếu giả sử $$w_j>0\implies z_jw_j=\rho_j-\frac{\lambda}{N}\leq0$$ (mâu thuẫn vì $$z_j>0$$).

Nếu giả sử $$w_j<0\implies z_jw_j=\rho_j+\frac{\lambda}{N}\geq0$$ (mâu thuẫn).

Vậy nghiệm duy nhất bắt buộc là $$w_j=0$$! (Khi $$w_j=0$$, ta chọn subgradient $$v=\frac{\rho_j}{\lambda/N}\in[-1,1]$$ thì phương trình $$0=\rho_j-\frac{\lambda}{N}v$$ thỏa mãn tuyệt đối!).

**Công thức Toán tử Ngưỡng mềm (Soft-Thresholding Operator):**

Gộp cả 3 trường hợp lại, công thức cập nhật chính xác cho từng trọng số $$w_j$$ trong Lasso là:

$$
w_j=\frac{1}{z_j}\mathcal{S}\left(\rho_j,\frac{\lambda}{N}\right)=\begin{cases}\dfrac{\rho_j-\frac{\lambda}{N}}{z_j} & \text{nếu }\rho_j>\frac{\lambda}{N}\\0 & \text{nếu }|\rho_j|\leq\frac{\lambda}{N}\\\dfrac{\rho_j+\frac{\lambda}{N}}{z_j} & \text{nếu }\rho_j<-\frac{\lambda}{N}\end{cases}
$$

Hay viết gọn lại:

$$
w_j=\frac{\mathrm{sign}(\rho_j)\cdot\max\left(0,|\rho_j|-\frac{\lambda}{N}\right)}{z_j}
$$

## 5. Giải thích Bản chất của Sparsity & Lựa chọn Đặc trưng (Feature Selection)

Từ chứng minh đại số của toán tử $$\mathcal{S}\left(\rho_j,\frac{\lambda}{N}\right)$$ và góc nhìn hình học, ta rút ra toàn bộ cơ chế lựa chọn đặc trưng của Lasso:

### 5.1. Góc nhìn Giải tích (Từ công thức Soft-Thresholding)

Đại lượng $$\rho_j=\frac{1}{N}X_{:,j}^TR^{(-j)}$$ chính là độ đóng góp thực tế của đặc trưng thứ $$j$$ vào việc giải thích phần sai số còn lại của mô hình.

Đại lượng $$\frac{\lambda}{N}$$ đóng vai trò là một ngưỡng sàng lọc (Threshold / Gatekeeper):

Nếu một đặc trưng thứ $$j$$ là nhiễu hoặc dư thừa, độ tương quan của nó với phần dư sẽ nhỏ hơn ngưỡng phạt: $$|\rho_j|\leq\frac{\lambda}{N}$$. Công thức Soft-Thresholding lập tức cắt cụt $$w_j=0$$ (Dead zone).

Chỉ những đặc trưng nào có sức mạnh giải thích vượt qua được rào cản $$|\rho_j|>\frac{\lambda}{N}$$ mới được phép giữ lại ($$w_j\neq0$$), và độ lớn của chúng cũng bị co lại một đoạn bằng $$\frac{\lambda}{Nz_j}$$.

### 5.2. Góc nhìn Hình học (Giao điểm của Đường đồng mức MSE và Miền ràng buộc)

Xét không gian trọng số 2 chiều $$(w_1,w_2)$$:

Hàm mất mát MSE $$\frac{1}{2N}\|XW+b-Y\|_2^2$$ có các đường đồng mức (contour lines) là các hình Elip đồng tâm xoay quanh nghiệm không phạt $$W_{\text{OLS}}$$.

Trong Ridge ($$L_2$$): Miền ràng buộc $$w_1^2+w_2^2\leq C$$ là một Hình tròn (không có góc nhọn). Khi hình Elip của MSE phình to ra để chạm vào hình tròn, tiếp điểm hầu như luôn nằm ở mặt cong bên ngoài các trục tọa độ (nơi cả $$w_1\neq0$$ và $$w_2\neq0$$), vì pháp tuyến của đường tròn biến thiên liên tục.

Trong Lasso ($$L_1$$): Miền ràng buộc $$|w_1|+|w_2|\leq C$$ là một Hình thoi (cầu đa diện) có các đỉnh nhọn nằm chính xác trên các trục tọa độ — ví dụ đỉnh $$(0,C)$$ nơi $$w_1=0$$, hoặc đỉnh $$(C,0)$$ nơi $$w_2=0$$. Trong không gian $$d$$ chiều, nó có các đỉnh, cạnh và mặt phẳng nằm trực tiếp trên các trục/siêu phẳng tọa độ. Khi các đường Elip của MSE mở rộng ra, xác suất cực kỳ cao là nó sẽ va phải các đỉnh nhọn hoặc cạnh sắc nằm trên trục tọa độ trước tiên $$\implies$$ tại đúng giao điểm đó, hàng loạt tọa độ $$w_j$$ bằng $$0$$ tuyệt đối!

### 5.3. Bảng đối chiếu trực diện Ridge ($$L_2$$) vs. Lasso ($$L_1$$)

| Tiêu chí Toán học | Ridge Regression ($$L_2$$) | Lasso Regression ($$L_1$$) |
|---|---|---|
| Thành phần phạt | $$\frac{\lambda}{2N}W^TW=\frac{\lambda}{2N}\sum_{j=1}^{d}w_j^2$$ | $$\frac{\lambda}{N}\|W\|_1=\frac{\lambda}{N}\sum_{j=1}^{d}|w_j|$$ |
| Đạo hàm phần phạt theo $$W$$ | $$\frac{\lambda}{N}W$$ (Tuyến tính theo $$W$$, giảm dần về $$0$$ khi $$W\to0$$) | $$\frac{\lambda}{N}\mathrm{sign}(W)$$ (Hằng số $$\pm\frac{\lambda}{N}$$, giữ nguyên lực đẩy tới tận điểm $$0$$) |
| Công thức cập nhật (khi cột $$X$$ trực chuẩn $$z_j=1$$) | $$w_j=\dfrac{\rho_j}{1+\frac{\lambda}{N}}$$ (Co tỷ lệ / Proportional Scaling — chỉ chia nhỏ chứ không bao giờ bằng $$0$$ nếu $$\rho_j\neq0$$) | $$w_j=\mathrm{sign}(\rho_j)\max\left(0,|\rho_j|-\frac{\lambda}{N}\right)$$ (Trừ ngưỡng cứng / Soft-Thresholding — bằng $$0$$ ngay khi $$|\rho_j|\leq\frac{\lambda}{N}$$) |
| Nghiệm đóng (Closed-form) | Có: $$\bar{W}=(\bar{X}^T\bar{X}+\lambda\tilde{I})^{-1}\bar{X}^TY$$ | Không có (Phải giải lặp bằng Coordinate Descent hoặc LARS / Proximal Gradient) |
| Tiên nghiệm Bayes (MAP Prior) | Phân phối Gaussian $$\mathcal{N}(0,\tau^2)$$ | Phân phối Laplace $$\mathrm{Laplace}(0,\tau)$$ |
| Tính thưa (Sparsity) & Chọn đặc trưng | Không ($$W$$ dày đặc - Dense, mọi đặc trưng đều giữ trọng số nhỏ khác $$0$$) | Có ($$W$$ thưa - Sparse, tự động loại bỏ đặc trưng thừa bằng cách gán $$w_j=0$$) |