# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát trong tập dữ liệu | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng (features) của mỗi mẫu | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu đầu vào (Design Matrix) | $$(N \times d)$$ | $$\mathbb{R}^{N \times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu thứ $$i$$ (dạng hàng: $$x_i^T$$) | $$(1 \times d)$$ | $$\mathbb{R}^{1 \times d}$$ |
| $$Y$$ | Vector nhãn mục tiêu thực tế (Ground truth, nhị phân) | $$(N \times 1)$$ | $$\{0, 1\}^N$$ |
| $$W$$ | Vector trọng số mô hình (Weights) | $$(d \times 1)$$ | $$\mathbb{R}^{d \times 1}$$ |
| $$b$$ | Hệ số chệch (Bias/Intercept) | $$(1 \times 1)$$ | $$\mathbb{R}$$ |
| $$\mathbf{1}_N$$ | Vector cột toàn phần tử $$1$$ | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$Z$$ | Vector logit (tổng tuyến tính trước phi tuyến) | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$\hat{Y}$$ | Vector xác suất dự đoán $$P(Y=1\vert{}X)$$ | $$(N \times 1)$$ | $$(0, 1)^N$$ |
| $$J(W, b)$$ | Hàm mất mát Binary Cross-Entropy | Vô hướng | $$\mathbb{R}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Ma trận dữ liệu $$X$$ biểu diễn tập hợp $$N$$ quan sát trong không gian $$d$$ chiều:

$$X = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d} \\ x_{21} & x_{22} & \cdots & x_{2d} \\ \vdots & \vdots & \ddots & \vdots \\ x_{N1} & x_{N2} & \cdots & x_{Nd} \end{bmatrix} = \begin{bmatrix} x_1^T \\ x_2^T \\ \vdots \\ x_N^T \end{bmatrix} \in \mathbb{R}^{N \times d}$$

Vector nhãn thực tế $$Y$$, vector tham số $$W$$, và hệ số chệch mở rộng:

$$Y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_N \end{bmatrix} \in \{0, 1\}^{N \times 1}, \quad W = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix} \in \mathbb{R}^{d \times 1}, \quad \mathbf{1}_N b = \begin{bmatrix} b \\ b \\ \vdots \\ b \end{bmatrix} \in \mathbb{R}^{N \times 1}$$

Khi biểu diễn dưới dạng tham số gộp (Augmented parameters) để triệt tiêu số hạng chệch $$b$$:

$$\tilde{X} = \begin{bmatrix} X & \mathbf{1}_N \end{bmatrix} = \begin{bmatrix} x_{11} & \cdots & x_{1d} & 1 \\ \vdots & \ddots & \vdots & \vdots \\ x_{N1} & \cdots & x_{Nd} & 1 \end{bmatrix} \in \mathbb{R}^{N \times (d+1)}, \quad \tilde{W} = \begin{bmatrix} W \\ b \end{bmatrix} = \begin{bmatrix} w_1 \\ \vdots \\ w_d \\ b \end{bmatrix} \in \mathbb{R}^{(d+1) \times 1}$$

# 2. Quy trình tính toán (Forward Pass)

## Biểu diễn giải tích từng bước

**Tổ hợp tuyến tính (Affine Transformation / Logit Computation):**

$$Z = XW + \mathbf{1}_N b$$

Đối với từng phần tử quan sát thứ $$i$$:

$$z_i = x_i^T W + b = \sum_{j=1}^d x_{ij} w_j + b$$

**Ánh xạ phi tuyến qua hàm Sigmoid (Logistic Function):**

Hàm chuẩn hóa logistic $$\sigma: \mathbb{R} \to (0, 1)$$ được áp dụng theo từng phần tử (element-wise):

$$\hat{Y} = \sigma(Z) = \frac{1}{1 + e^{-Z}} = \begin{bmatrix} \sigma(z_1) \\ \sigma(z_2) \\ \vdots \\ \sigma(z_N) \end{bmatrix}$$

Trong đó, từng xác suất biên lượng giá trị:

$$\hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-(x_i^T W + b)}} = \frac{e^{x_i^T W + b}}{1 + e^{x_i^T W + b}}$$

## Chiếu kích thước (Dimension Tracking)

$$\begin{aligned} Z &= \underbrace{X}_{(N \times d)} \cdot \underbrace{W}_{(d \times 1)} + \underbrace{\mathbf{1}_N b}_{(N \times 1)} = \underbrace{(N \times 1)}_{\text{Matrix Multiplication}} + \underbrace{(N \times 1)}_{\text{Vector Addition}} \longrightarrow (N \times 1) \\ \hat{Y} &= \sigma\left(\underbrace{Z}_{(N \times 1)}\right) \xrightarrow{\text{element-wise}} (N \times 1) \end{aligned}$$

## Ý nghĩa toán học và hình học

**Log-odds (Tỷ số logit):** Tỷ số khả dĩ giữa xác suất biến cố xảy ra so với biến cố không xảy ra được định nghĩa là Odds:

$$\text{Odds} = \frac{p_i}{1 - p_i}$$

Lấy logarit tự nhiên của Odds (Log-odds):

$$\ln\left(\frac{\hat{y}_i}{1 - \hat{y}_i}\right) = \ln\left(\frac{\frac{1}{1 + e^{-z_i}}}{1 - \frac{1}{1 + e^{-z_i}}}\right) = \ln\left(e^{z_i}\right) = z_i = x_i^T W + b$$

Mô hình Logistic Regression thiết lập một mối quan hệ tuyến tính giữa các biến đặc trưng đầu vào và log-odds của biến mục tiêu, đóng vai trò là hàm liên kết chính tắc (Canonical Link Function) trong họ phân phối lũy thừa.

**Siêu phẳng quyết định (Decision Boundary):** Ranh giới phân chia hai lớp được xác định tại ngưỡng xác suất trung hòa $$\hat{y}_i = 0.5$$:

$$\hat{y}_i = 0.5 \iff \sigma(z_i) = 0.5 \iff z_i = 0 \iff x_i^T W + b = 0$$

Phương trình $$x^T W + b = 0$$ là một siêu phẳng $$ (d-1) $$ chiều trong không gian Euclid $$\mathbb{R}^d$$. Vector trọng số $$W$$ là vector pháp tuyến của siêu phẳng này.

**Ý nghĩa khoảng cách ký hiệu:** Đại lượng $$z_i$$ tỉ lệ thuận với khoảng cách đại số từ điểm $$x_i$$ đến siêu phẳng:

$$\text{dist}(x_i, \mathcal{H}) = \frac{x_i^T W + b}{\Vert{}W\Vert{}_2} = \frac{z_i}{\Vert{}W\Vert{}_2}$$

Điểm nằm càng xa siêu phẳng về phía nửa không gian dương ($$z_i \gg 0$$), $$\hat{y}_i \to 1$$. Điểm nằm càng sâu trong nửa không gian âm ($$z_i \ll 0$$), $$\hat{y}_i \to 0$$.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Suy dẫn từ Ước lượng Hợp lý Cực đại (MLE)

Giả thiết các biến quan sát $$y_i$$ độc lập có điều kiện với nhau khi biết $$x_i$$ và tuân theo phân phối Bernoulli với tham số thành công $$p_i = P(Y=1\vert{}x_i) = \hat{y}_i$$:

$$Y_i \mid x_i, W, b \sim \text{Bernoulli}(p_i)$$

Hàm khối xác suất (Probability Mass Function) của một quan sát đơn lẻ:

$$P(Y_i = y_i \mid x_i; W, b) = p_i^{y_i} (1 - p_i)^{1 - y_i}, \quad y_i \in \{0, 1\}$$

Do các quan sát độc lập cùng phân phối (i.i.d.), hàm hợp lý (Likelihood Function) trên toàn bộ tập dữ liệu kích thước $$N$$ là tích các xác suất thành phần:

$$L(W, b) = \prod_{i=1}^N P(Y_i = y_i \mid x_i; W, b) = \prod_{i=1}^N \hat{y}_i^{y_i} (1 - \hat{y}_i)^{1 - y_i}$$

Lấy logarit tự nhiên hai vế thu được hàm Hợp lý Logarit (Log-Likelihood):

$$\ell(W, b) = \ln L(W, b) = \sum_{i=1}^N \left[ y_i \ln(\hat{y}_i) + (1 - y_i) \ln(1 - \hat{y}_i) \right]$$

Nguyên lý MLE yêu cầu tìm bộ tham số $$\left(W_{\mathrm{MLE}}, b_{\mathrm{MLE}}\right)$$ tối đa hóa $$\ell(W,b)$$:

$$\left(W_{\mathrm{MLE}}, b_{\mathrm{MLE}}\right) = \arg\max_{W,b}\ell(W,b) = \arg\min_{W,b}\left(-\frac{1}{N}\ell(W,b)\right)$$

Đặt $$J(W, b) = -\frac{1}{N} \ell(W, b)$$, ta thu được hàm mất mát Binary Cross-Entropy (BCE) chuẩn hóa theo số lượng mẫu:

### 1. Dạng tổng đại số

$$J(W, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln\left(\sigma(x_i^T W + b)\right) + (1 - y_i) \ln\left(1 - \sigma(x_i^T W + b)\right) \right]$$

### 2. Dạng vector hóa ma trận

Khai triển thông qua tích vô hướng của các vector:

$$J(W, b) = -\frac{1}{N} \left[ Y^T \ln(\hat{Y}) + (\mathbf{1}_N - Y)^T \ln(\mathbf{1}_N - \hat{Y}) \right]$$

Trong đó toán tử $$\ln(\cdot)$$ được áp dụng theo từng phần tử lên vector.

**Kiểm tra kích thước vô hướng:**

$$J(W, b) = -\frac{1}{N} \left( \underbrace{Y^T}_{(1 \times N)} \underbrace{\ln(\hat{Y})}_{(N \times 1)} + \underbrace{(\mathbf{1}_N - Y)^T}_{(1 \times N)} \underbrace{\ln(\mathbf{1}_N - \hat{Y})}_{(N \times 1)} \right) \longrightarrow (1 \times 1)$$

Kết quả hàm mất mát là một đại lượng vô hướng thuộc $$\mathbb{R}^+$$.

# 4. Cơ chế Học & Tối ưu hóa (Backward Pass / Gradient / Closed-form Solution)

## Bổ đề vi phân của hàm Sigmoid

Với $$\sigma(z) = \frac{1}{1 + e^{-z}} = (1 + e^{-z})^{-1}$$:

$$\frac{d\sigma(z)}{dz} = -(1 + e^{-z})^{-2} \cdot (-e^{-z}) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z)(1 - \sigma(z))$$

## Suy dẫn Gradient bằng giải tích vi phân ma trận

Ký hiệu sai số dự đoán tại từng mẫu là $$e_i = \hat{y}_i - y_i$$. Xét đạo hàm riêng của $$J$$ theo biến trung gian $$z_i$$:

$$\begin{aligned} \frac{\partial J}{\partial z_i} &= -\frac{1}{N} \left[ \frac{y_i}{\hat{y}_i} \frac{\partial \hat{y}_i}{\partial z_i} - \frac{1 - y_i}{1 - \hat{y}_i} \frac{\partial \hat{y}_i}{\partial z_i} \right] \\ &= -\frac{1}{N} \left[ \frac{y_i}{\hat{y}_i} \hat{y}_i(1 - \hat{y}_i) - \frac{1 - y_i}{1 - \hat{y}_i} \hat{y}_i(1 - \hat{y}_i) \right] \\ &= -\frac{1}{N} \left[ y_i(1 - \hat{y}_i) - (1 - y_i)\hat{y}_i \right] \\ &= -\frac{1}{N} [y_i - y_i \hat{y}_i - \hat{y}_i + y_i \hat{y}_i] = \frac{1}{N} (\hat{y}_i - y_i) \end{aligned}$$

Định nghĩa vector sai số toàn cục $$E \in \mathbb{R}^{N \times 1}$$:

$$E = \hat{Y} - Y = \begin{bmatrix} \hat{y}_1 - y_1 \\ \vdots \\ \hat{y}_N - y_N \end{bmatrix}$$

Áp dụng quy tắc chuỗi đa biến (Vector Chain Rule):

$$\nabla_W J = \sum_{i=1}^N \frac{\partial J}{\partial z_i} \frac{\partial z_i}{\partial W}$$

Vì $$z_i = x_i^T W + b \implies \frac{\partial z_i}{\partial W} = x_i \in \mathbb{R}^{d \times 1}$$, do đó:

$$\nabla_W J = \frac{1}{N} \sum_{i=1}^N x_i (\hat{y}_i - y_i) = \frac{1}{N} X^T (\hat{Y} - Y)$$

Tương tự với hệ số chệch $$b$$, do $$\frac{\partial z_i}{\partial b} = 1$$:

$$\nabla_b J = \frac{\partial J}{\partial b} = \frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i) = \frac{1}{N} \mathbf{1}_N^T (\hat{Y} - Y)$$

**Kiểm tra tính tương thích kích thước (Dimension Matching)**

$$\begin{aligned} \nabla_W J &= \frac{1}{N} \underbrace{X^T}_{(d \times N)} \underbrace{(\hat{Y} - Y)}_{(N \times 1)} = (d \times 1) \equiv \text{shape}(W) \\ \nabla_b J &= \frac{1}{N} \underbrace{\mathbf{1}_N^T}_{(1 \times N)} \underbrace{(\hat{Y} - Y)}_{(N \times 1)} = (1 \times 1) \equiv \text{shape}(b) \end{aligned}$$

Phép chuyển vị $$X^T$$ kích thước $$(d \times N)$$ đóng vai trò chiếu sai số từ không gian dữ liệu $$N$$ chiều về không gian tham số $$d$$ chiều, bảo toàn nguyên tắc gradient đồng chiều với biến số.

## Bản chất phương trình đạo hàm triệt tiêu & Vắng mặt nghiệm đóng

Điều kiện bậc nhất để tìm điểm dừng cực tiểu (First-Order Necessary Condition):

$$\nabla_W J = \mathbf{0} \iff \frac{1}{N} X^T (\sigma(XW + \mathbf{1}_N b) - Y) = \mathbf{0}_d$$

**Lý do không tồn tại Closed-form Solution:** Phương trình trên là một hệ phương trình siêu việt phi tuyến (system of transcendental equations). Toán tử phi tuyến $$\sigma(\cdot)$$ liên kết không thể phân tách hay đảo ngược thông qua các phép toán đại số ma trận cơ bản (như phép nghịch đảo ma trận $$(X^TX)^{-1}$$ trong Ordinary Least Squares).

Do đó, không tồn tại biểu thức nghiệm đóng giải tích cho $$(W, b)$$. Bắt buộc phải áp dụng các phương pháp tối ưu hóa số lặp (Iterative Numerical Optimization).

## Các thuật toán tối ưu hóa

**Gradient Descent (Cập nhật bậc 1):**

$$W^{(t+1)} = W^{(t)} - \eta \nabla_W J = W^{(t)} - \frac{\eta}{N} X^T (\hat{Y}^{(t)} - Y)$$

$$b^{(t+1)} = b^{(t)} - \eta \nabla_b J = b^{(t)} - \frac{\eta}{N} \mathbf{1}_N^T (\hat{Y}^{(t)} - Y)$$

với $$\eta > 0$$ là tốc độ học (learning rate).

**Phương pháp Newton-Raphson & Thuật toán IRLS (Iteratively Reweighted Least Squares):**

Sử dụng thông tin độ cong bậc hai qua ma trận Hessian $$H \in \mathbb{R}^{d \times d}$$:

$$H = \nabla_W^2 J = \frac{\partial}{\partial W^T} \left( \frac{1}{N} X^T (\sigma(XW) - Y) \right) = \frac{1}{N} X^T \left( \frac{\partial \sigma(Z)}{\partial Z^T} \right) X$$

Định nghĩa ma trận trọng số biến thiên $$S \in \mathbb{R}^{N \times N}$$ dạng đường chéo:

$$S = \text{diag}\left(\hat{y}_1(1 - \hat{y}_1), \hat{y}_2(1 - \hat{y}_2), \dots, \hat{y}_N(1 - \hat{y}_N)\right)$$

Khi đó ma trận Hessian có dạng đại số toàn phương:

$$H = \frac{1}{N} X^T S X$$

Công thức cập nhật Newton-Raphson tại bước lặp $$t$$:

$$W^{(t+1)} = W^{(t)} - H^{-1} \nabla_W J = W^{(t)} - (X^T S^{(t)} X)^{-1} X^T (\hat{Y}^{(t)} - Y)$$

Biến đổi về dạng bình phương tối thiểu có trọng số (Weighted Least Squares):

$$\begin{aligned} W^{(t+1)} &= (X^T S^{(t)} X)^{-1} X^T S^{(t)} \left( X W^{(t)} - (S^{(t)})^{-1} (\hat{Y}^{(t)} - Y) \right) \\ &= (X^T S^{(t)} X)^{-1} X^T S^{(t)} \tilde{Z}^{(t)} \end{aligned}$$

với $$\tilde{Z}^{(t)} = X W^{(t)} - (S^{(t)})^{-1} (\hat{Y}^{(t)} - Y)$$ là biến phản hồi điều chỉnh (Adjusted response).

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Phân tích tính lồi toàn cục (Global Convexity)

Hàm mục tiêu $$J(W)$$ lồi nghiêm ngặt khi và chỉ khi ma trận Hessian $$H$$ là ma trận xác định dương ($$H \succ 0$$).

Xét dạng toàn phương của Hessian với vector bất kỳ $$v \in \mathbb{R}^d, v \neq \mathbf{0}$$:

$$v^T H v = v^T \left( \frac{1}{N} X^T S X \right) v = \frac{1}{N} (Xv)^T S (Xv)$$

Đặt $$u = Xv \in \mathbb{R}^{N \times 1}$$:

$$v^T H v = \frac{1}{N} u^T S u = \frac{1}{N} \sum_{i=1}^N s_{ii} u_i^2$$

Do hàm sigmoid thỏa mãn $$\hat{y}_i \in (0, 1)$$, các phần tử trên đường chéo của $$S$$:

$$s_{ii} = \hat{y}_i(1 - \hat{y}_i) \in (0, 0.25] > 0, \quad \forall i = 1, \dots, N$$

Suy ra $$S$$ là ma trận đường chéo xác định dương ($$S \succ 0$$).

Nếu ma trận dữ liệu $$X$$ có các cột độc lập tuyến tính, tức $$\text{rank}(X) = d$$ ($$N \ge d$$):

$$v \neq \mathbf{0} \implies u = Xv \neq \mathbf{0}$$

Vì tồn tại ít nhất một phần tử $$u_k \neq 0$$ và $$s_{kk} > 0$$, ta có:

$$v^T H v = \frac{1}{N} \sum_{i=1}^N s_{ii} u_i^2 > 0 \implies H \succ 0$$

Hệ quả toán học: Hàm mất mát $$J(W, b)$$ là hàm lồi nghiêm ngặt (strictly convex). Hàm số không có bất kỳ điểm cực tiểu địa phương (local minima) nào ngoài một điểm cực tiểu toàn cục (global minimum) duy nhất. Các thuật toán tối ưu bậc 1 hay bậc 2 đều được đảm bảo hội tụ về nghiệm tối ưu toàn cục.

## Vấn đề phân tách tuyến tính hoàn hảo (Perfect Separation Problem)

Hiện tượng suy biến toán học xảy ra khi tập dữ liệu huấn luyện có thể phân tách tuyến tính tuyệt đối (Linearly Separable), tức tồn tại một siêu phẳng $$(W, b)$$ sao cho:

$$\begin{cases} x_i^T W + b > 0 & \text{với mọi } y_i = 1 \\ x_i^T W + b < 0 & \text{với mọi } y_i = 0 \end{cases}$$

**Cơ chế bùng nổ trọng số:** Khi đó, để tối đa hóa hàm hợp lý:

$$L(W, b) \to 1 \iff \hat{y}_i \to y_i \iff \begin{cases} \sigma(z_i) \to 1 & (y_i = 1) \\ \sigma(z_i) \to 0 & (y_i = 0) \end{cases}$$

Điều này đòi hỏi $$z_i \to +\infty$$ khi $$y_i=1$$ và $$z_i \to -\infty$$ khi $$y_i=0$$.

Do các vector đặc trưng $$x_i$$ bị chặn, điều kiện $$z_i \to \pm\infty$$ chỉ đạt được khi độ lớn của chuẩn vector trọng số tiến ra vô cực:

$$\Vert{}W\Vert{}_2 \to \infty$$

**Hậu quả giải tích:** Cực đại của hàm hợp lý không thể đạt được tại bất kỳ điểm hữu hạn nào trong không gian $$\mathbb{R}^d$$. Quá trình Gradient Descent sẽ liên tục đẩy $$\Vert{}W\Vert{}_2$$ tăng vô hạn, ma trận Hessian dần trở nên suy biến ($$s_{ii} \to 0 \implies H \to \mathbf{0}$$), gây hiện tượng triệt tiêu gradient (Vanishing Gradient) ở các vùng bão hòa của hàm Sigmoid.

**Khắc phục giải tích:** Bổ sung số hạng điều chuẩn $$L_2$$ (Ridge Penalty) vào hàm mất mát:

$$J_{\text{reg}}(W, b) = J(W, b) + \frac{\lambda}{2} \|W\|_2^2$$

Khi đó ma trận Hessian mới trở thành:

$$H_{\text{reg}} = \frac{1}{N} X^T S X + \lambda I_d$$

Do $$\lambda > 0$$, ma trận $$H_{\text{reg}}$$ luôn có tất cả các giá trị riêng bị chặn dưới bởi $$\lambda$$:

$$\lambda_{\min}(H_{\text{reg}}) \ge \lambda > 0$$

Điều này khôi phục tính lồi mạnh (Strong Convexity), giữ cho chuẩn nghiệm $$\Vert{}W\Vert{}_2$$ luôn hữu hạn và loại bỏ hoàn toàn sự bất ổn định số học khi dữ liệu phân tách hoàn hảo.