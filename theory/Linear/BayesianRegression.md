Hồi quy Bayes (Bayesian Regression) là một phương pháp tiếp cận theo thống kê Bayes, trong đó các trọng số của mô hình $$W$$ không được coi là những hằng số cố định tối ưu duy nhất như trong hồi quy cổ điển (Frequentist), mà được coi là các biến ngẫu nhiên đi kèm với một phân phối xác suất.

Cách tiếp cận này không chỉ đưa ra một giá trị dự đoán đơn lẻ, mà còn lượng hóa được độ bất định (uncertainty) của mô hình. Dưới đây là toàn bộ giải phẫu toán học về không gian ma trận, hàm hợp lý, tiên nghiệm, hậu nghiệm và quá trình dự đoán Bayesian.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

Để chuẩn hóa ký hiệu, ta sử dụng ma trận thiết kế mở rộng $$\bar{X}$$ (đã gộp cột $$1$$ cho hệ số chệch $$b$$ vào trong vector trọng số $$\bar{W}$$).

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| $$X$$ hoặc $$\bar{X}$$ | Ma trận đặc trưng đầu vào | $$N \times (d+1)$$ | $$N$$ mẫu, $$d$$ đặc trưng cộng 1 cột hằng số $$1$$. |
| $$Y$$ | Vector nhãn thực tế | $$N \times 1$$ | $$N$$ giá trị mục tiêu thực tế. |
| $$\bar{W}$$ | Vector trọng số ngẫu nhiên | $$(d+1) \times 1$$ | Các hệ số hồi quy là biến ngẫu nhiên tuân theo phân phối xác suất. |
| $$\sigma^2$$ | Phương sai nhiễu dữ liệu | $$1 \times 1$$ (Scalar) | Độ lớn của nhiễu Gaussian cộng thêm vào quan sát ($$\epsilon \sim \mathcal{N}(0, \sigma^2)$$). |
| $$\mu_0, \Sigma_0$$ | Kỳ vọng & Hiệp phương sai Tiên nghiệm | $$(d+1) \times 1$$ và $$(d+1) \times (d+1)$$ | Thông tin giả định ban đầu về $$\bar{W}$$ trước khi nhìn thấy dữ liệu. |
| $$\mu_N, \Sigma_N$$ | Kỳ vọng & Hiệp phương sai Hậu nghiệm | $$(d+1) \times 1$$ và $$(d+1) \times (d+1)$$ | Phân phối xác suất cập nhật của $$\bar{W}$$ sau khi đã quan sát dữ liệu $$(X, Y)$$. |

## 2. Hàm Hợp lý (Likelihood Function)

Giả định rằng mỗi nhãn quan sát $$y_i$$ sinh ra từ giá trị tuyến tính lý tưởng $$\bar{x}_i^T \bar{W}$$ cộng với một nhiễu ngẫu nhiên tuân theo phân phối chuẩn Gaussian có kỳ vọng $$0$$ và phương sai $$\sigma^2$$:

$$
y_i = \bar{x}_i^T \bar{W} + \epsilon_i, \quad \text{với } \epsilon_i \sim \mathcal{N}(0, \sigma^2)
$$

Do đó, xác suất sinh ra một quan sát $$y_i$$ khi biết đầu vào $$\bar{x}_i$$ và trọng số $$\bar{W}$$ là một hàm mật độ Gaussian:

$$
P(y_i \mid \bar{x}_i, \bar{W}, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left(-\frac{(y_i - \bar{x}_i^T \bar{W})^2}{2\sigma^2}\right)
$$

Với toàn bộ $$N$$ mẫu độc lập, Hàm hợp lý (Likelihood) của toàn bộ tập dữ liệu $$Y$$ là tích xác suất của các thành phần:

$$
P(Y \mid \bar{X}, \bar{W}, \sigma^2) = \prod_{i=1}^{N} \mathcal{N}(y_i \mid \bar{x}_i^T \bar{W}, \sigma^2) = (2\pi \sigma^2)^{-\frac{N}{2}} \exp\left(-\frac{1}{2\sigma^2}(\bar{X}\bar{W} - Y)^T(\bar{X}\bar{W} - Y)\right)
$$

Kiểm tra kích thước trong số mũ: $$(\bar{X}\bar{W} - Y)^T$$ là $$1 \times N$$ nhân với $$(\bar{X}\bar{W} - Y)$$ là $$N \times 1 \rightarrow 1 \times 1$$ (một số thực dương).

## 3. Phân phối Tiên nghiệm (Prior Distribution)

Trước khi nhìn vào bất kỳ dữ liệu huấn luyện nào, ta đưa ra niềm tin ban đầu (tiên nghiệm) về phân phối của vector trọng số $$\bar{W}$$. Trong Bayesian Regression, tiên nghiệm này được chọn là Phân phối chuẩn đa biến (Multivariate Gaussian Distribution) có kỳ vọng $$\mu_0$$ và ma trận hiệp phương sai $$\Sigma_0$$:

$$
P(\bar{W}) = \mathcal{N}(\bar{W} \mid \mu_0, \Sigma_0) = (2\pi)^{-\frac{d+1}{2}} |\Sigma_0|^{-\frac{1}{2}} \exp\left(-\frac{1}{2}(\bar{W} - \mu_0)^T \Sigma_0^{-1}(\bar{W} - \mu_0)\right)
$$

**Trường hợp cầu hóa đơn giản (Spherical Prior):** Thường người ta giả định kỳ vọng ban đầu bằng $$\mu_0 = \mathbf{0}$$ và ma trận hiệp phương sai là $$\Sigma_0 = \alpha^{-1} I$$ (với độ chính xác $$\alpha > 0$$). Khi đó:

$$
P(\bar{W}) = \mathcal{N}(\bar{W} \mid \mathbf{0}, \alpha^{-1} I) = \left(\frac{\alpha}{2\pi}\right)^{\frac{d+1}{2}} \exp\left(-\frac{\alpha}{2}\bar{W}^T \bar{W}\right)
$$

**Mối liên hệ ẩn:** Nếu ta tìm giá trị trọng số có xác suất hậu nghiệm cực đại (MAP) dưới tiên nghiệm này, hàm mục tiêu thu được chính xác là Ridge Regression ($$L_2$$ Regularization) với hệ số phạt $$\lambda = \frac{\sigma^2}{\alpha}$$.

## 4. Phân phối Hậu nghiệm (Posterior Distribution)

Theo Định lý Bayes, phân phối hậu nghiệm của trọng số $$\bar{W}$$ sau khi quan sát tập dữ liệu $$(X, Y)$$ tỷ lệ thuận với tích giữa Hàm hợp lý và Phân phối tiên nghiệm:

$$
P(\bar{W} \mid Y, \bar{X}) = \frac{P(Y \mid \bar{X}, \bar{W})P(\bar{W})}{P(Y \mid \bar{X})} \propto P(Y \mid \bar{X}, \bar{W}, \sigma^2)P(\bar{W})
$$

Vì cả Likelihood và Prior đều là phân phối Gaussian, nên theo tính chất liên hợp (Conjugate Prior), phân phối hậu nghiệm $$P(\bar{W} \mid Y, \bar{X})$$ cũng là một phân phối Gaussian:

$$
P(\bar{W} \mid Y, \bar{X}) = \mathcal{N}(\bar{W} \mid \mu_N, \Sigma_N)
$$

**Chứng minh công thức tính Kỳ vọng $$\mu_N$$ và Hiệp phương sai $$\Sigma_N$$ (Khai triển số mũ):**

Gộp các thành phần số mũ từ Likelihood và Prior (bỏ qua các hằng số không chứa $$\bar{W}$$):

$$
\ln P(\bar{W} \mid Y, \bar{X}) = -\frac{1}{2\sigma^2}(\bar{X}\bar{W} - Y)^T(\bar{X}\bar{W} - Y) - \frac{1}{2}(\bar{W} - \mu_0)^T \Sigma_0^{-1}(\bar{W} - \mu_0) + \text{const}
$$

Khai triển và thu gọn các số hạng chứa $$\bar{W}$$ theo dạng toàn phương (bậc 2) và bậc nhất:

$$
\ln P(\bar{W} \mid Y, \bar{X}) = -\frac{1}{2}\left[\bar{W}^T\left(\Sigma_0^{-1} + \frac{1}{\sigma^2}\bar{X}^T\bar{X}\right)\bar{W} - 2\bar{W}^T\left(\Sigma_0^{-1}\mu_0 + \frac{1}{\sigma^2}\bar{X}^T Y\right) + \text{const}\right]
$$

So sánh với dạng chuẩn của số mũ phân phối chuẩn đa biến $$-\frac{1}{2}(\bar{W} - \mu_N)^T \Sigma_N^{-1}(\bar{W} - \mu_N) = -\frac{1}{2}\left[\bar{W}^T\Sigma_N^{-1}\bar{W} - 2\bar{W}^T\Sigma_N^{-1}\mu_N + \dots\right]$$, ta đồng nhất các hệ số ma trận:

**Ma trận Hiệp phương sai Hậu nghiệm $$\Sigma_N$$:**

$$
\Sigma_N^{-1} = \Sigma_0^{-1} + \frac{1}{\sigma^2}\bar{X}^T\bar{X} \implies \Sigma_N = \left(\Sigma_0^{-1} + \frac{1}{\sigma^2}\bar{X}^T\bar{X}\right)^{-1}
$$

Kiểm tra kích thước: $$\Sigma_0^{-1}$$ là $$(d+1) \times (d+1)$$, $$\bar{X}^T\bar{X}$$ là $$(d+1) \times (d+1) \rightarrow \Sigma_N$$ có kích thước chuẩn $$(d+1) \times (d+1)$$.

**Vector Kỳ vọng Hậu nghiệm $$\mu_N$$:**

$$
\Sigma_N^{-1}\mu_N = \Sigma_0^{-1}\mu_0 + \frac{1}{\sigma^2}\bar{X}^T Y \implies \mu_N = \Sigma_N\left(\Sigma_0^{-1}\mu_0 + \frac{1}{\sigma^2}\bar{X}^T Y\right)
$$

Kiểm tra kích thước: $$\Sigma_N$$ là $$(d+1) \times (d+1)$$ nhân với vector tổng vế phải kích thước $$(d+1) \times 1 \rightarrow \mu_N$$ có kích thước $$(d+1) \times 1$$.

## 5. Dự đoán Bayesian (Bayesian Prediction)

Trong hồi quy cổ điển, khi có một điểm dữ liệu mới $$\bar{x}_*$$, ta chỉ dùng một trọng số duy nhất $$\hat{W}$$ để tính dự đoán $$\hat{y}_* = \bar{x}_*^T \hat{W}$$ (Cho ra một giá trị vô hướng cố định).

Trong Bayesian Regression, thay vì dùng một trọng số cố định, ta tính Phân phối dự đoán biên (Posterior Predictive Distribution) bằng cách tích phân trên toàn bộ không gian khả dĩ của $$\bar{W}$$ có trọng số theo xác suất hậu nghiệm của chúng:

$$
P(y_* \mid \bar{x}_*, X, Y) = \int P(y_* \mid \bar{x}_*, \bar{W}, \sigma^2)P(\bar{W} \mid X, Y)\,d\bar{W}
$$

**Chứng minh Phân phối Dự đoán là một Phân phối Gaussian:**

Bên trong tích phân là tích của hai hàm Gaussian:

$$
P(y_* \mid \bar{x}_*, \bar{W}, \sigma^2) = \mathcal{N}(y_* \mid \bar{x}_*^T \bar{W}, \sigma^2)
$$

$$
P(\bar{W} \mid X, Y) = \mathcal{N}(\bar{W} \mid \mu_N, \Sigma_N)
$$

Vì tích phân của tích hai hàm Gaussian theo biến trọng số tuyến tính cũng là một hàm Gaussian, nên phân phối dự đoán $$P(y_* \mid \bar{x}_*, X, Y)$$ thu được chính xác là một phân phối chuẩn $$\mathcal{N}(y_* \mid \mu_*, \sigma_*^2)$$ với:

**Giá trị dự đoán trung bình ($$\mu_*$$):**

$$
\mu_* = \mathbb{E}[y_*] = \bar{x}_*^T \mu_N
$$

(Dùng kỳ vọng hậu nghiệm $$\mu_N$$ để tính dự đoán giống hệt như mô hình tuyến tính thông thường).

**Phương sai dự đoán ($$\sigma_*^2$$ — Lượng hóa độ bất định):**

$$
\sigma_*^2 = \mathrm{Var}(y_*) = \underbrace{\sigma^2}_{\text{Nhiễu dữ liệu}} + \underbrace{\bar{x}_*^T \Sigma_N \bar{x}_*}_{\text{Độ bất định của trọng số mô hình}}
$$

**Ý nghĩa sâu sắc của phương sai dự đoán $$\sigma_*^2$$:**

Phương sai này được cấu thành từ 2 nguồn rõ rệt:

- **Nguồn thứ nhất ($$\sigma^2$$):** Nhiễu nội tại bẩm sinh của dữ liệu (Aleatoric uncertainty) — không thể khử dù có thu thập bao nhiêu mẫu đi nữa.
- **Nguồn thứ hai ($$\bar{x}_*^T \Sigma_N \bar{x}_*$$):** Độ bất định do thiếu thông tin của mô hình (Epistemic / Model uncertainty). Ở những vùng không gian mà dữ liệu huấn luyện thưa thớt (xa cụm dữ liệu cũ), ma trận hiệp phương sai hậu nghiệm $$\Sigma_N$$ có các giá trị lớn $$\implies$$ làm cho phương sai dự đoán $$\sigma_*^2$$ phình to ra, báo hiệu cho mô hình biết rằng: "Điểm dữ liệu mới này nằm ngoài vùng hiểu biết, độ tin cậy của dự đoán rất thấp!".