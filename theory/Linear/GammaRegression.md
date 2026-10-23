**Hồi quy Gamma (Gamma Regression)** là một mô hình thuộc họ Mô hình Tuyến tính Tổng quát (GLM), chuyên dùng để mô hình hóa và dự đoán các biến mục tiêu $$Y$$ liên tục nhưng **bị chặn dưới bởi giá trị dương nghiêm ngặt** ($$y_i > 0$$), và thường có phân phối lệch phải (skewed to the right) — chẳng hạn như chi phí y tế, thời gian chờ đợi, kích thước bồi thường bảo hiểm, hoặc lượng mưa.

Dưới đây là toàn bộ giải phẫu toán học về không gian ma trận, phân phối Gamma, hàm hợp lý, các hàm liên kết (Log và Inverse) và cơ chế tối ưu hóa.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

| **Ký hiệu** | **Tên gọi** | **Kích thước (Shape)** | **Chi tiết biểu diễn bên trong** |
|---|---|---|---|
| **$$X$$** | Ma trận đặc trưng đầu vào | $$(N \times d)$$ | $$N$$ mẫu (hàng), $$d$$ đặc trưng (cột). Ký hiệu hàng thứ $$i$$ là véc-tơ dòng $$x_i^T \in \mathbb{R}^{1 \times d}$$. |
| **$$Y$$** | Vector nhãn thực tế dương | $$(N \times 1)$$ | $$Y = [y_1, y_2, \dots, y_N]^T$$ với $$y_i > 0$$. |
| **$$W$$** | Vector trọng số (Weights) | $$(d \times 1)$$ | $$W = [w_1, w_2, \dots, w_d]^T$$. |
| **$$b$$** | Hệ số chệch (Bias / Intercept) | $$(1 \times 1)$$ | Hằng số thực $$w_0$$. |
| **$$\eta$$** | Vector dự báo tuyến tính | $$(N \times 1)$$ | $$\eta = XW + b \cdot \mathbf{1}_{N \times 1}$$ — kết quả dự báo trung gian trên toàn trục số thực. |
| **$$\mu$$** | Vector kỳ vọng (Trung bình) | $$(N \times 1)$$ | $$\mu = [\mu_1, \mu_2, \dots, \mu_N]^T$$ với $$\mu_i = \mathbb{E}[Y_i \mid x_i] > 0$$. |
| **$$\nu$$** (hoặc $$k$$) | Tham số hình dạng (Shape parameter) | $$(1 \times 1)$$ | Hằng số dương quy định độ lệch của phân phối Gamma. |

## 2. Phân phối Gamma & Tính chất Dữ liệu Liên tục Dương

Biến ngẫu nhiên $$Y$$ tuân theo phân phối Gamma với tham số hình dạng $$\nu > 0$$ và tham số tỷ lệ (rate) $$\beta > 0$$ có hàm mật độ xác suất (Probability Density Function - PDF) cho một quan sát đơn lẻ $$y$$ là:

$$P(y \mid \nu, \beta) = \frac{\beta^\nu}{\Gamma(\nu)} y^{\nu - 1} e^{-\beta y}$$

*(Trong đó $$\Gamma(\nu) = \int_0^\infty t^{\nu-1} e^{-t} dt$$ là hàm Gamma mở rộng của giai thừa).*

**Biểu diễn lại theo Kỳ vọng $$\mu$$ và Tham số phân tán:** Trong ngữ cảnh của GLM, ta tham số hóa lại phân phối bằng cách đặt kỳ vọng $$\mu = \frac{\nu}{\beta}$$ (do đó tỷ lệ $$\beta = \frac{\nu}{\mu}$$). Khi đó, PDF được viết lại thành:

$$P(y \mid \mu, \nu) = \frac{1}{\Gamma(\nu)} \left( \frac{\nu}{\mu} \right)^\nu y^{\nu - 1} \exp\left( -\frac{\nu y}{\mu} \right)$$

**Tính chất cốt lõi của phân phối Gamma:**

1. **Kỳ vọng và Phương sai:**

   $$\mathbb{E}[Y \mid \mu] = \mu \quad \text{và} \quad \mathrm{Var}(Y \mid \mu) = \frac{\mu^2}{\nu} = \mathrm{const} \cdot \mu^2$$

   *Điểm đặc biệt:* Phương sai của phân phối Gamma **tỷ lệ thuận với bình phương của kỳ vọng ($$\mu^2$$)**. Điều này có nghĩa là khi giá trị trung bình $$\mu$$ lớn, độ biến động (phương sai) cũng bùng nổ rất nhanh. Phân phối này cực kỳ phù hợp với dữ liệu tài chính hoặc bảo hiểm (nơi các khoản chi phí lớn thường dao động mạnh hơn rất nhiều so với chi phí nhỏ).
2. **Miền giá trị:** Biến $$y$$ chỉ nhận giá trị dương thực sự ($$y \in (0, +\infty)$$).

## 3. Hàm liên kết (Link Functions) trong Gamma Regression

Vì kỳ vọng $$\mu_i$$ bị chặn dưới bởi $$0$$ ($$\mu_i \in (0, +\infty)$$), ta phải sử dụng các hàm liên kết đảm bảo ánh xạ từ không gian dự báo tuyến tính $$\eta_i \in (-\infty, +\infty)$$ sang miền giá trị dương. Có **hai hàm liên kết phổ biến nhất** trong Gamma Regression:

### 3.1. Hàm liên kết Logarit (Log Link — Phổ biến nhất trong thực tế)

- **Hàm liên kết:**

  $$\eta_i = \ln(\mu_i) \implies \mu_i = \exp(\eta_i) = \exp(x_i^T W + b)$$
- **Ưu điểm:** Giúp diễn giải hệ số $$W$$ dễ dàng tương tự như Poisson Regression hoặc Logistic Regression (tăng một đơn vị đặc trưng làm thay đổi kỳ vọng theo tỷ lệ phần trăm/hàm mũ).

### 3.2. Hàm liên kết Nghịch đảo (Inverse Link — Hàm liên kết chính tắc / Canonical Link)

- Theo lý thuyết Họ phân phối mũ, tham số tự nhiên của phân phối Gamma dẫn đến hàm liên kết chính tắc là **hàm nghịch đảo (Inverse Link)**:

  $$\eta_i = \frac{1}{\mu_i} \implies \mu_i = \frac{1}{\eta_i} = \frac{1}{x_i^T W + b}$$
- **Hạn chế:** Khi dùng hàm Inverse, mô hình đòi hỏi ràng buộc nghiêm ngặt $$x_i^T W + b > 0$$ trên mọi mẫu dữ liệu để tránh việc kỳ vọng $$\mu_i$$ bị đổi dấu âm hoặc tiến đến vô cực. Do đó, Log Link thường được ưa chuộng hơn trong các ứng dụng thực tế.

## 4. Hàm Hợp lý (Gamma Likelihood) & Log-Likelihood

Để ước lượng trọng số $$W$$ và $$b$$, ta áp dụng phương pháp Ước lượng hợp lý cực đại (MLE).

### 4.1. Hàm Hợp lý (Likelihood Function)

Giả sử có $$N$$ mẫu độc lập $$(x_i, y_i)$$. Hàm hợp lý của toàn bộ tập dữ liệu là:

$$L(W, b, \nu) = \prod_{i=1}^{N} \frac{1}{\Gamma(\nu)} \left( \frac{\nu}{\mu_i} \right)^\nu y_i^{\nu - 1} \exp\left( -\frac{\nu y_i}{\mu_i} \right)$$

### 4.2. Hàm Log-Likelihood ($$\ell$$)

Lấy logarit tự nhiên hai vế của hàm Likelihood (bỏ qua các hằng số không chứa $$\mu_i$$ hoặc $$y_i$$ vì chúng không ảnh hưởng đến quá trình tối ưu hóa $$W, b$$):

$$\ell(W, b) = \sum_{i=1}^{N} \left[ \nu \ln\left(\frac{\nu}{\mu_i}\right) + (\nu - 1)\ln(y_i) - \frac{\nu y_i}{\mu_i} - \ln\Gamma(\nu) \right]$$

Rút gọn biểu thức bằng cách tách $$\ln(\mu_i)$$ và nhân hệ số:

$$\ell(W, b) = \sum_{i=1}^{N} \left[ \nu \ln(\nu) - \nu \ln(\mu_i) - \frac{\nu y_i}{\mu_i} + \mathrm{const} \right]$$

Thay thế $$\mu_i$$ thông qua hàm liên kết Log ($$\mu_i = \exp(x_i^T W + b)$$):

$$\ell(W, b) = \sum_{i=1}^{N} \left[ -\nu (x_i^T W + b) - \nu y_i \exp\left(- (x_i^T W + b)\right) \right] + \mathrm{const}$$

**Biểu diễn dưới dạng Ma trận và Véc-tơ:** Gọi $$\mathbf{1}_{N \times 1}$$ là véc-tơ cột toàn số 1, và ký hiệu phép toán $$\exp(\cdot)$$ áp dụng theo từng phần tử:

$$\ell(W, b) = -\nu \mathbf{1}^T (XW + b \mathbf{1}) - \nu Y^T \exp\left(- (XW + b \mathbf{1})\right)$$

## 5. Cơ chế Tối ưu hóa (Gradient / Score Function)

Để tìm $$W$$ và $$b$$ cực đại hóa hàm Log-Likelihood, ta tính đạo hàm riêng theo từng thành phần trọng số $$w_j$$.

### 5.1. Đạo hàm riêng theo Trọng số $$W$$ ($$\frac{\partial \ell}{\partial W}$$)

Sử dụng quy tắc chuỗi trên tổng thể các quan sát:

$$\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{N} \nu \left( \frac{y_i - \mu_i}{\mu_i^2} \right) \frac{\partial \mu_i}{\partial w_j}$$

Với hàm liên kết Log ($$\mu_i = \exp(x_i^T W + b)$$), đạo hàm $$\frac{\partial \mu_i}{\partial w_j} = \mu_i x_{ij}$$. Thay vào ta được:

$$\frac{\partial \ell}{\partial w_j} = \sum_{i=1}^{N} \nu \left( \frac{y_i - \mu_i}{\mu_i} \right) x_{ij} = \sum_{i=1}^{N} \nu \left( \frac{y_i}{\mu_i} - 1 \right) x_{ij}$$

**Chuyển đổi sang Dạng Ma trận cho toàn bộ vector $$W$$ ($$\frac{\partial \ell}{\partial W}$$):**

$$\frac{\partial \ell}{\partial W} = \nu X^T \left( \frac{Y - \mu}{\mu} \right)$$

*(Trong đó $$\frac{Y - \mu}{\mu}$$ là phép chia phần tử tuyệt đối element-wise giữa vector sai số và vector kỳ vọng).*

- **Kiểm tra kích thước:** $$X^T$$ có kích thước $$(d \times N)$$ nhân với vector kích thước $$(N \times 1) \rightarrow$$ kết quả là một véc-tơ có kích thước $$(d \times 1)$$, **khớp tuyệt đối** với kích thước của $$W$$.

### 5.2. Đạo hàm riêng theo Hệ số chệch $$b$$ ($$\frac{\partial \ell}{\partial b}$$)

$$\frac{\partial \ell}{\partial b} = \nu \mathbf{1}_{1 \times N}^T \left( \frac{Y - \mu}{\mu} \right) \quad \in \mathbb{R}$$

### 5.3. Kết luận về Thuật toán Giải

Hệ phương trình đạo hàm:

$$X^T \left( \frac{Y - \mu}{\mu} \right) = \mathbf{0}$$

Do sự xuất hiện của kỳ vọng $$\mu_i = \exp(x_i^T W + b)$$ nằm ở mẫu số và bên trong hàm mũ, phương trình này hoàn toàn **phi tuyến tính**. Do đó, Gamma Regression **không có công thức nghiệm đóng (closed-form)**, và bắt buộc phải giải bằng các phương pháp tối ưu số học lồi (như Gradient Ascent hoặc Newton-Raphson / IRLS). Vì hàm Log-Likelihood của Gamma Regression là hàm lồi trên miền khả dị, thuật toán tối ưu sẽ hội tụ an toàn về điểm cực đại toàn cục duy nhất.