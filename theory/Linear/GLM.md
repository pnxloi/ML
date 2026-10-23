Mô hình Tuyến tính Tổng quát (Generalized Linear Models - GLM) là một khung lý thuyết thống kê thống nhất do John Nelder và Robert Wedderburn đề xuất vào năm 1972. GLM mở rộng Hồi quy tuyến tính thông thường để xử lý các dạng biến mục tiêu $$Y$$ không tuân theo phân phối chuẩn (Gaussian), chẳng hạn như biến nhị phân (phân loại), biến đếm (số lượng sự kiện), hay biến dương liên tục (phân phối Gamma, Exponential).

Dưới đây là toàn bộ giải phẫu toán học về khái niệm GLM, họ phân phối mũ (Exponential Family) và vai trò cốt lõi của hàm liên kết (Link Function).

## 1. Khái niệm & Ba thành phần cốt lõi của GLM

Trong hồi quy tuyến tính cổ điển, ta giả định biến mục tiêu $$Y \mid X \sim \mathcal{N}(XW+b, \sigma^2)$$, nghĩa là kỳ vọng $$\mu = \mathbb{E}[Y \mid X]$$ nằm trên toàn bộ trục số thực $$(-\infty, +\infty)$$ và phương sai là hằng số độc lập với kỳ vọng.

Tuy nhiên, thực tế có nhiều bài toán vi phạm giả định này:

- **Biến nhị phân ($$Y \in \{0,1\}$$):** Kỳ vọng $$\mu = P(Y=1 \mid X)$$ phải nằm trong đoạn $$[0,1]$$.
- **Biến đếm ($$Y \in \{0,1,2,\ldots\}$$):** Kỳ vọng $$\mu > 0$$ luôn dương, và phương sai thường tăng tỷ lệ thuận với kỳ vọng ($$\mathrm{Var}(Y)=\mu$$).

Để giải quyết triệt để, GLM tổng quát hóa thông qua 3 thành phần cấu thành:

**Thành phần ngẫu nhiên (Random Component):** Biến mục tiêu $$Y$$ được giả định tuân theo một phân phối xác suất bất kỳ nằm trong Họ phân phối mũ (Exponential Family), với giá trị kỳ vọng là $$\mu = \mathbb{E}[Y \mid X]$$.

**Thành phần hệ thống (Systematic Component):** Một tổ hợp tuyến tính các đặc trưng đầu vào, gọi là Hàm dự báo tuyến tính (Linear Predictor), ký hiệu là $$\eta$$:

$$
\eta = XW+b
$$

Kích thước ma trận: $$X \in \mathbb{R}^{N \times d}$$, $$W \in \mathbb{R}^{d \times 1}$$, $$b \in \mathbb{R}$$, dẫn đến vector dự báo $$\eta \in \mathbb{R}^{N \times 1}$$.

**Hàm liên kết (Link Function $$g(\cdot)$$):** Một hàm đơn điệu, khả vi dùng để bắc cầu nối giữa kỳ vọng của biến ngẫu nhiên $$\mu$$ và dự báo tuyến tính $$\eta$$:

$$
\eta = g(\mu) \iff \mu = g^{-1}(\eta)
$$

Hàm này cho phép ánh xạ miền giá trị bị chặn của $$\mu$$ (ví dụ $$[0,1]$$ hoặc $$(0,+\infty)$$) ra toàn bộ trục số thực $$(-\infty,+\infty)$$ để tương thích hoàn hảo với $$\eta = XW+b$$.

## 2. Họ phân phối mũ (Exponential Family)

Trái tim thống kê của GLM là giả định rằng phân phối xác suất của $$Y$$ phải thuộc Họ phân phối mũ (Exponential Dispersion Family).

### 2.1. Dạng tổng quát của Họ phân phối mũ

Một phân phối xác suất của biến ngẫu nhiên $$y$$ (với một quan sát đơn lẻ) được gọi là thuộc họ phân phối mũ nếu hàm mật độ hoặc xác suất của nó có thể viết dưới dạng chuẩn tắc:

$$
P(y \mid \theta, \phi) = \exp\left(\frac{y\theta-b(\theta)}{a(\phi)}+c(y,\phi)\right)
$$

Trong đó:

- $$\theta$$ (Natural Parameter / Canonical Parameter): Tham số tự nhiên (hoặc tham số chính tắc) của phân phối.
- $$\phi$$ (Dispersion Parameter): Tham số phân tán (thường đóng vai trò là phương sai hoặc hệ số tỷ lệ, ví dụ $$\sigma^2$$).
- $$b(\theta)$$ (Log-Partition Function): Hàm phân vùng logarit — đây là một hàm khả vi giữ vai trò sinh ra kỳ vọng và phương sai của phân phối.
- $$c(y,\phi)$$ (Base Measure): Hàm cơ sở chỉ phụ thuộc vào $$y$$ và $$\phi$$, không chứa tham số $$\theta$$.

### 2.2. Chứng minh Kỳ vọng và Phương sai từ Họ phân phối mũ

Một đặc tính toán học kỳ diệu của họ phân phối mũ là đạo hàm bậc nhất và bậc hai của hàm $$b(\theta)$$ sinh ra trực tiếp giá trị kỳ vọng $$\mu$$ và phương sai $$\mathrm{Var}(Y)$$ của biến ngẫu nhiên.

**Bước 1: Chứng minh tổng tích phân bằng 1**

Vì $$P(y \mid \theta, \phi)$$ là một hàm mật độ xác suất hợp lệ, tích phân (hoặc tổng) của nó trên toàn bộ không gian mẫu luôn bằng $$1$$:

$$
\int \exp\left(\frac{y\theta-b(\theta)}{a(\phi)}+c(y,\phi)\right)dy=1
$$

**Bước 2: Đạo hàm bậc nhất theo $$\theta$$ ⟹ Kỳ vọng $$\mathbb{E}[Y]$$**

Lấy đạo hàm hai vế theo tham số tự nhiên $$\theta$$:

$$
\frac{\partial}{\partial\theta}\int \exp\left(\frac{y\theta-b(\theta)}{a(\phi)}+c(y,\phi)\right)dy=0
$$

Đưa đạo hàm vào trong dấu tích phân:

$$
\int \frac{y-b'(\theta)}{a(\phi)}\exp\left(\frac{y\theta-b(\theta)}{a(\phi)}+c(y,\phi)\right)dy=0
$$

Vì phân phối xác suất nhân với biểu thức trong ngoặc có tích phân bằng $$0$$, ta tách ra:

$$
\frac{1}{a(\phi)}\int yP(y \mid \theta,\phi)dy-\frac{b'(\theta)}{a(\phi)}\int P(y \mid \theta,\phi)dy=0
$$

Vì $$\int P(y)dy=1$$ và định nghĩa kỳ vọng $$\mathbb{E}[Y]=\int yP(y)dy$$:

$$
\frac{1}{a(\phi)}\mathbb{E}[Y]-\frac{b'(\theta)}{a(\phi)}\cdot 1=0 \implies \mathbb{E}[Y]=\mu=b'(\theta)
$$

**Kết luận:** Đạo hàm bậc nhất của hàm log-partition $$b(\theta)$$ cho ra chính xác kỳ vọng $$\mu$$ của phân phối!

**Bước 3: Đạo hàm bậc hai theo $$\theta$$ ⟹ Phương sai $$\mathrm{Var}(Y)$$**

Lấy tiếp đạo hàm bậc hai theo $$\theta$$ (hoặc đạo hàm vế trái của bước 2 thêm một lần nữa), áp dụng quy tắc thương số và tính chất kỳ vọng của bình phương sai số, ta thu được phương sai tổng quát của họ phân phối mũ:

$$
\mathrm{Var}(Y)=b''(\theta)\cdot a(\phi)
$$

**Kết luận:** Phương sai của biến mục tiêu trong GLM tỷ lệ thuận với đạo hàm bậc hai $$b''(\theta)$$ nhân với tham số phân tán $$a(\phi)$$.

### 2.3. Ví dụ kinh điển: Phân phối Bernoulli (Logistic Regression)

Để thấy rõ cách một phân phối cụ thể khớp vào cấu trúc họ phân phối mũ, xét biến nhị phân $$y \in \{0,1\}$$ với xác suất $$P(y=1)=p$$ và $$P(y=0)=1-p$$:

$$
P(y \mid p)=p^y(1-p)^{1-y}=\left(\frac{p}{1-p}\right)^y(1-p)
$$

Biến đổi biểu thức dưới dạng hàm mũ $$\exp(\ln(\cdot))$$:

$$
P(y \mid p)=\exp\left(y\ln\left(\frac{p}{1-p}\right)+\ln(1-p)\right)
$$

Đồng nhất các hệ số với dạng chuẩn của họ phân phối mũ:

- **Tham số tự nhiên:** $$\theta=\ln\left(\frac{p}{1-p}\right)$$ (chính là hàm Log-odds).
- **Suy ngược lại xác suất $$p$$ theo $$\theta$$:** $$p=\frac{1}{1+e^{-\theta}}=\sigma(\theta)$$ (chính là Hàm Sigmoid!).
- **Hàm phân vùng:** $$b(\theta)=-\ln(1-p)=\ln(1+e^\theta)$$.
- **Tham số phân tán:** $$a(\phi)=1$$.

Kiểm tra công thức kỳ vọng:

$$
\mu=b'(\theta)=\frac{d}{d\theta}\ln(1+e^\theta)=\frac{e^\theta}{1+e^\theta}=p=\mathbb{E}[Y]
$$

Khớp hoàn toàn với xác suất kỳ vọng của phân phối Bernoulli!

## 3. Hàm liên kết (Link Function) & Hàm liên kết chính tắc (Canonical Link)

### 3.1. Định nghĩa Hàm liên kết

Hàm liên kết $$g(\mu)$$ kết nối kỳ vọng $$\mu$$ với thành phần tuyến tính $$\eta=XW+b$$:

$$
\eta=g(\mu)
$$

Yêu cầu toán học của $$g(\mu)$$: Phải là một hàm khả vi liên tục và đơn điệu nghiêm ngặt trên miền giá trị của $$\mu$$.

### 3.2. Hàm liên kết chính tắc (Canonical Link Function)

Trong họ phân phối mũ, khi ta chọn hàm liên kết sao cho tham số tự nhiên $$\theta$$ trùng khớp hoàn toàn với dự báo tuyến tính $$\eta$$ ($$\theta=\eta$$), thì hàm liên kết đó được gọi là Hàm liên kết chính tắc (Canonical Link).

Sử dụng hàm liên kết chính tắc mang lại những ưu điểm toán học tối ưu trong giải tích tối ưu hóa (như đảm bảo ma trận Hessian của hàm hợp lý là xác định âm, hàm mất mát lồi toàn cục và cấu trúc đạo hàm gọn gàng).

### 3.3. Bảng tổng hợp các GLM phổ biến dựa trên Họ phân phối mũ

| Tên mô hình (GLM) | Phân phối của $$Y$$ | Miền giá trị của $$\mu$$ | Hàm liên kết chính tắc (Canonical Link: $$\eta=\theta$$) | Hàm ngược (Inverse Link: $$\mu=g^{-1}(\eta)$$) |
|---|---|---|---|---|
| Linear Regression | Gaussian (Chuẩn) | $$(-\infty,+\infty)$$ | Identity: $$\eta=\mu$$ | $$\mu=\eta$$ |
| Logistic Regression | Bernoulli / Binomial | $$[0,1]$$ | Logit: $$\eta=\ln\left(\frac{\mu}{1-\mu}\right)$$ | Sigmoid: $$\mu=\frac{1}{1+e^{-\eta}}$$ |
| Poisson Regression | Poisson (Biến đếm) | $$[0,+\infty)$$ | Log: $$\eta=\ln(\mu)$$ | Exponential: $$\mu=e^\eta$$ |
| Gamma Regression | Gamma (Dương liên tục) | $$(0,+\infty)$$ | Negative Inverse: $$\eta=-\frac{1}{\mu}$$ | $$\mu=-\frac{1}{\eta}$$ |