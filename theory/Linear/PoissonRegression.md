Hồi quy Poisson (Poisson Regression) là một mô hình thuộc họ Mô hình Tuyến tính Tổng quát (GLM), chuyên dùng để mô hình hóa và dự đoán dữ liệu đếm (Count Data) — tức là các biến mục tiêu $$Y$$ nhận giá trị nguyên không âm ($$y_i \in \{0,1,2,3,\ldots\}$$, ví dụ: số lượng cuộc gọi đến tổng đài trong 1 giờ, số lượng xe tai nạn tại một giao lộ, số lượng bệnh nhân đến khám...).

Dưới đây là toàn bộ giải phẫu toán học về không gian ma trận, phân phối Poisson, hàm hợp lý, hàm liên kết logarit và cơ chế tối ưu hóa.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| $$X$$ | Ma trận đặc trưng đầu vào | $$(N \times d)$$ | $$N$$ mẫu (hàng), $$d$$ đặc trưng (cột). Ký hiệu hàng thứ $$i$$ là véc-tơ dòng $$x_i^T \in \mathbb{R}^{1 \times d}$$. |
| $$Y$$ | Vector nhãn thực tế (Dữ liệu đếm) | $$(N \times 1)$$ | $$Y = [y_1, y_2, \ldots, y_N]^T$$ với $$y_i \in \{0,1,2,\ldots\}$$. |
| $$W$$ | Vector trọng số (Weights) | $$(d \times 1)$$ | $$W = [w_1, w_2, \ldots, w_d]^T$$. |
| $$b$$ | Hệ số chệch (Bias / Intercept) | $$(1 \times 1)$$ | Hằng số thực $$w_0$$. |
| $$\eta$$ | Vector dự báo tuyến tính | $$(N \times 1)$$ | $$\eta = XW + b \cdot \mathbf{1}_{N \times 1}$$ — kết quả dự báo trung gian trên toàn trục số thực. |
| $$\mu$$ | Vector kỳ vọng (Tốc độ xuất hiện) | $$(N \times 1)$$ | $$\mu = [\mu_1, \mu_2, \ldots, \mu_N]^T$$ với $$\mu_i = \mathbb{E}[Y_i \mid x_i] > 0$$. |

## 2. Phân phối Poisson & Tính chất Dữ liệu Đếm

Biến ngẫu nhiên $$Y$$ tuân theo phân phối Poisson với tham số kỳ vọng (tốc độ sự kiện) $$\mu > 0$$ có hàm khối xác suất (Probability Mass Function - PMF) cho một quan sát đơn lẻ $$y$$ là:

$$P(Y = y \mid \mu) = \frac{\mu^y e^{-\mu}}{y!}$$

Tính chất cốt lõi của phân phối Poisson:

**Kỳ vọng bằng Phương sai (Equidispersion):**

$$\mathbb{E}[Y \mid \mu] = \mu \quad \text{và} \quad \operatorname{Var}(Y \mid \mu) = \mu$$

Đây là đặc điểm đặc thù phân biệt Poisson với hồi quy tuyến tính (vốn giả định phương sai là một hằng số độc lập với kỳ vọng). Trong Poisson, khi số đếm trung bình $$\mu$$ tăng lên, độ biến động (phương sai) cũng tăng theo tỷ lệ tương ứng.

**Miền giá trị của kỳ vọng:** Vì $$y$$ là số đếm, tốc độ kỳ vọng $$\mu$$ bắt buộc phải mang giá trị dương nghiêm ngặt ($$\mu > 0$$).

## 3. Hàm liên kết (Link Function) & Dự báo tuyến tính

Vì kỳ vọng $$\mu_i$$ bị chặn dưới bởi $$0$$ ($$\mu_i \in (0, +\infty)$$), ta không thể dùng hàm liên kết đồng nhất ($$\mu_i = x_i^T W + b$$) vì vế phải có thể nhận giá trị âm.

Để khắc phục, GLM sử dụng Hàm liên kết chính tắc (Canonical Link) của phân phối Poisson là Hàm Logarit (Log Link):

$$\eta_i = \ln(\mu_i)$$

Lấy hàm ngược (Inverse Link) để biểu diễn kỳ vọng $$\mu_i$$ theo dự báo tuyến tính $$\eta_i$$:

$$\mu_i = \exp(\eta_i) = \exp(x_i^T W + b)$$

**Biểu diễn dưới dạng Ma trận cho toàn bộ $$N$$ mẫu:**

$$\mu = \exp(XW + b\mathbf{1})$$

(Lưu ý: Phép toán $$\exp(\cdot)$$ được áp dụng theo từng phần tử - element-wise trên vector kích thước $$(N \times 1)$$).

**Chiếu kích thước:**

$$X_{(N \times d)} \cdot W_{(d \times 1)} + b_{(1 \times 1)\text{ broadcast}} \rightarrow \eta_{(N \times 1)} \xrightarrow{\exp} \mu_{(N \times 1)}$$

## 4. Hàm Hợp lý (Poisson Likelihood) & Log-Likelihood

Để huấn luyện mô hình, ta áp dụng phương pháp Ước lượng hợp lý cực đại (Maximum Likelihood Estimation - MLE).

### 4.1. Hàm Hợp lý (Likelihood Function)

Giả sử $$N$$ mẫu dữ liệu $$ (x_i, y_i) $$ độc lập với nhau. Hàm hợp lý của toàn bộ tập dữ liệu biểu diễn xác suất sinh ra các nhãn thực tế $$Y$$ khi biết đặc trưng $$X$$ và trọng số là tích các xác suất thành phần:

$$\mathcal{L}(W,b) = \prod_{i=1}^{N} P(y_i \mid x_i,W,b) = \prod_{i=1}^{N} \frac{\mu_i^{y_i}e^{-\mu_i}}{y_i!} = \prod_{i=1}^{N} \frac{\left(\exp(x_i^T W+b)\right)^{y_i}\exp\left(-\exp(x_i^T W+b)\right)}{y_i!}$$

### 4.2. Hàm Log-Likelihood ($$\ell(W,b)$$)

Để tính toán dễ dàng và tránh tràn số khi nhân các xác suất nhỏ, ta lấy logarit tự nhiên hai vế của hàm Likelihood:

$$\ell(W,b) = \ln \mathcal{L}(W,b) = \sum_{i=1}^{N} \ln\left(\frac{\mu_i^{y_i}e^{-\mu_i}}{y_i!}\right)$$

$$\ell(W,b) = \sum_{i=1}^{N} \left[y_i \ln(\mu_i) - \mu_i - \ln(y_i!)\right]$$

Thay thế $$\ln(\mu_i) = x_i^T W+b$$ và $$\mu_i = \exp(x_i^T W+b)$$ vào biểu thức:

$$\ell(W,b) = \sum_{i=1}^{N} \left[y_i(x_i^T W+b) - \exp(x_i^T W+b) - \ln(y_i!)\right]$$

**Biểu diễn gọn dưới dạng Ma trận và Véc-tơ:**

Gọi $$\mathbf{1}_{N \times 1}$$ là véc-tơ cột toàn số 1.

$$\ell(W,b) = Y^T(XW+b\mathbf{1}) - \mathbf{1}^T\exp(XW+b\mathbf{1}) - \sum_{i=1}^{N}\ln(y_i!)$$

(Trong đó $$Y^T(XW+b\mathbf{1})$$ là tích vô hướng của hai vector $$(1 \times N)$$ và $$(N \times 1)$$ cho ra một số vô hướng).

## 5. Cơ chế Tối ưu hóa (Gradient / Score Function)

Mục tiêu của thuật toán là tìm $$W$$ và $$b$$ để cực đại hóa hàm Log-Likelihood $$\ell(W,b)$$ (tương đương cực tiểu hóa hàm mất mát $$-\ell$$).

### 5.1. Đạo hàm riêng theo Trọng số $$W$$ (Score Function)

Xét đạo hàm của hàm Log-Likelihood theo một thành phần trọng số đơn lẻ $$w_j$$:

$$\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{N}\left(\frac{y_i}{\mu_i}\frac{\partial \mu_i}{\partial w_j} - \frac{\partial \mu_i}{\partial w_j}\right) = \sum_{i=1}^{N}\left(\frac{y_i}{\mu_i}-1\right)\frac{\partial \mu_i}{\partial w_j}$$

Vì $$\mu_i = \exp(x_i^T W+b)$$, đạo hàm của nó theo $$w_j$$ là $$\frac{\partial \mu_i}{\partial w_j} = \mu_i x_{ij}$$. Thay vào ta được:

$$\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{N}\left(\frac{y_i}{\mu_i}-1\right)\mu_i x_{ij} = \sum_{i=1}^{N}(y_i-\mu_i)x_{ij}$$

**Chuyển đổi sang Dạng Ma trận cho toàn bộ vector $$W$$ ($$\frac{\partial \ell}{\partial W}$$):**

$$\frac{\partial \ell}{\partial W} = X^T(Y-\mu)$$

**Kiểm tra kích thước:** $$X^T$$ có kích thước $$(d \times N)$$ nhân với $$Y-\mu$$ có kích thước $$(N \times 1)$$, kết quả là một véc-tơ có kích thước $$(d \times 1)$$, khớp tuyệt đối với kích thước của $$W$$.

### 5.2. Đạo hàm riêng theo Hệ số chệch $$b$$ ($$\frac{\partial \ell}{\partial b}$$)

$$\frac{\partial \ell}{\partial b} = \sum_{i=1}^{N}(y_i-\mu_i) = \mathbf{1}_{1 \times N}^T(Y-\mu) \in \mathbb{R}$$

### 5.3. Bản chất Phi tuyến tính của Nghiệm

Hệ phương trình đạo hàm bằng véc-tơ không:

$$X^T(Y-\mu)=0 \Longrightarrow X^T\left(Y-\exp(XW+b\mathbf{1})\right)=0$$

Vì hàm mũ $$\exp(\cdot)$$ chứa biến $$W$$ nằm ở vế trái, phương trình này là một hệ phương trình phi tuyến tính. Do đó, Poisson Regression không có công thức nghiệm đóng (closed-form), mà bắt buộc phải giải bằng các phương pháp tối ưu số học lồi (như Gradient Ascent hoặc phương pháp Newton-Raphson / Fisher Scoring / Iteratively Reweighted Least Squares - IRLS).

Tuy nhiên, nhờ vào tính chất lồi toàn cục của hàm Log-Likelihood trong GLM, các thuật toán tối ưu chắc chắn sẽ hội tụ về đúng điểm cực đại toàn cầu duy nhất (Global Maximum).