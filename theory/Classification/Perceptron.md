# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng chiều đặc trưng (Dimension of feature space) | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu đầu vào (Design Matrix) | $$(N \times d)$$ | $$\mathbb{R}^{N \times d}$$ |
| $$x_i$$ | Vector đặc trưng của mẫu thứ $$i$$ (dạng hàng $$x_i^T$$) | $$(1 \times d)$$ | $$\mathbb{R}^{1 \times d}$$ |
| $$Y$$ | Vector nhãn mục tiêu lưỡng cực (Bipolar labels) | $$(N \times 1)$$ | $$\{-1, +1\}^N$$ |
| $$W$$ | Vector trọng số pháp tuyến của siêu phẳng | $$(d \times 1)$$ | $$\mathbb{R}^{d \times 1}$$ |
| $$b$$ | Hệ số chệch (Bias) | $$(1 \times 1)$$ | $$\mathbb{R}$$ |
| $$\mathbf{1}_N$$ | Vector cột đơn vị | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$Z$$ | Vector khoảng cách đại số chưa chuẩn hóa (Activation scores) | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$\hat{Y}$$ | Vector nhãn dự đoán rời rạc | $$(N \times 1)$$ | $$\{-1, +1\}^N$$ |
| $$\mathcal{M}$$ | Tập chỉ số các mẫu bị phân lớp sai (Misclassified set) | Tập hợp rời rạc | $$\mathcal{M} \subseteq \{1, \dots, N\}$$ |
| $$\eta$$ | Tốc độ học (Learning rate) | Vô hướng | $$\mathbb{R}^+$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Ma trận dữ liệu $$X$$ gồm $$N$$ vector hàng $$x_i^T \in \mathbb{R}^{1 \times d}$$:

$$X = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d} \\ x_{21} & x_{22} & \cdots & x_{2d} \\ \vdots & \vdots & \ddots & \vdots \\ x_{N1} & x_{N2} & \cdots & x_{Nd} \end{bmatrix} = \begin{bmatrix} x_1^T \\ x_2^T \\ \vdots \\ x_N^T \end{bmatrix} \in \mathbb{R}^{N \times d}$$

Vector nhãn thực tế $$Y$$ và vector tham số $$W$$:

$$Y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_N \end{bmatrix} \in \{-1, +1\}^{N \times 1}, \quad W = \begin{bmatrix} w_1 \\ w_2 \\ \vdots \\ w_d \end{bmatrix} \in \mathbb{R}^{d \times 1}$$

Dạng tham số và dữ liệu mở rộng (Augmented space) tích hợp hệ số chệch $$b$$:

$$\tilde{X} = \begin{bmatrix} X & \mathbf{1}_N \end{bmatrix} = \begin{bmatrix} x_1^T & 1 \\ x_2^T & 1 \\ \vdots & \vdots \\ x_N^T & 1 \end{bmatrix} \in \mathbb{R}^{N \times (d+1)}, \quad \tilde{W} = \begin{bmatrix} W \\ b \end{bmatrix} = \begin{bmatrix} w_1 \\ \vdots \\ w_d \\ b \end{bmatrix} \in \mathbb{R}^{(d+1) \times 1}$$

# 2. Quy trình tính toán (Forward Pass)

## Biểu diễn giải tích từng bước

**Biến đổi Affine (Tính giá trị kích hoạt tuyến tính):**

$$Z = XW + \mathbf{1}_N b$$

Xét trên từng phần tử quan sát $$i$$:

$$z_i = x_i^T W + b = \sum_{j=1}^d x_{ij} w_j + b$$

Hoặc dưới dạng biến số mở rộng:

$$z_i = \tilde{x}_i^T \tilde{W}, \quad \text{với } \tilde{x}_i = \begin{bmatrix} x_i \\ 1 \end{bmatrix} \in \mathbb{R}^{(d+1) \times 1}$$

**Ánh xạ rời rạc qua hàm dấu (Signum Activation Function):**

$$\hat{Y} = \mathrm{sgn}(Z) = \begin{bmatrix} \mathrm{sgn}(z_1) \\ \mathrm{sgn}(z_2) \\ \vdots \\ \mathrm{sgn}(z_N) \end{bmatrix}$$

Hàm kích hoạt $$\mathrm{sgn}: \mathbb{R} \to \{-1, +1\}$$ xác định trên từng phần tử:

$$\hat{y}_i = \mathrm{sgn}(z_i) = \begin{cases} +1 & \text{nếu } z_i \ge 0 \\ -1 & \text{nếu } z_i < 0 \end{cases}$$

## Chiếu kích thước (Dimension Tracking)

$$\begin{aligned} Z &= \underbrace{X}_{(N \times d)} \cdot \underbrace{W}_{(d \times 1)} + \underbrace{\mathbf{1}_N b}_{(N \times 1)} = \underbrace{(N \times 1)}_{\text{Matrix Multiplication}} + \underbrace{(N \times 1)}_{\text{Vector Addition}} \longrightarrow (N \times 1) \\ \hat{Y} &= \mathrm{sgn}\left(\underbrace{Z}_{(N \times 1)}\right) \xrightarrow{\text{element-wise}} (N \times 1) \end{aligned}$$

## Ý nghĩa toán học và hình học

**Siêu phẳng phân chia (Linear Decision Boundary):** Ranh giới phân loại trong không gian $$\mathbb{R}^d$$ là tập mức 0:

$$\mathcal{H} = \{x \in \mathbb{R}^d \mid x^T W + b = 0\}$$

$$\mathcal{H}$$ là một phẳng con affine có số chiều $$d - 1$$. Vector $$W \in \mathbb{R}^d$$ đóng vai trò là vector pháp tuyến trực giao với mọi vector nằm trên siêu phẳng $$\mathcal{H}$$.

**Khoảng cách hình học có dấu (Signed Euclidean Distance):** Khoảng cách từ một điểm $$x_i$$ bất kỳ đến siêu phẳng $$\mathcal{H}$$:

$$\mathrm{dist}(x_i, \mathcal{H}) = \frac{x_i^T W + b}{\Vert{}W\Vert{}_2} = \frac{z_i}{\Vert{}W\Vert{}_2}$$

**Lề hàm số (Functional Margin):** Đại lượng kiểm tra tính chính xác của phân lớp:

$$\gamma_i = y_i (x_i^T W + b) = y_i z_i$$

- Nếu $$\gamma_i > 0$$: Điểm $$x_i$$ được phân loại đúng (cùng dấu với $$y_i$$).
- Nếu $$\gamma_i \le 0$$: Điểm $$x_i$$ bị phân loại sai hoặc nằm chính xác trên siêu phẳng. Điểm này thuộc tập $$\mathcal{M}$$.

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Suy dẫn từ Tiêu chuẩn Perceptron (Perceptron Criterion)

Hàm mất mát lý tưởng cho bài toán phân loại nhị phân là hàm mất mát 0-1 (Zero-One Loss):

$$J_{0-1}(W, b) = \sum_{i=1}^N \mathbb{I}(\hat{y}_i \neq y_i) = \sum_{i=1}^N \mathbb{I}(y_i (x_i^T W + b) \le 0)$$

Trong đó $$\mathbb{I}(\cdot)$$ là hàm chỉ thị (Indicator function).

**Hạn chế giải tích:** Hàm $$J_{0-1}$$ là hàm bước nhảy không liên tục (step function), có đạo hàm bằng $$\mathbf{0}$$ tại hầu hết mọi nơi ($$\nabla J_{0-1} = \mathbf{0}$$) và không xác định tại các điểm gián đoạn. Tối ưu hóa $$J_{0-1}$$ trực tiếp là một bài toán NP-khó (NP-hard).

Để khắc phục, Rosenblatt thiết lập hàm mất mát đo lường mức độ vi phạm khoảng cách của các điểm bị phân lớp sai, gọi là Tiêu chuẩn Perceptron (Perceptron Criterion):

- Đối với mẫu phân loại đúng ($$y_i (x_i^T W + b) > 0$$), tổn thất bằng $$0$$.
- Đối với mẫu phân loại sai ($$i \in \mathcal{M}$$), ta có $$y_i (x_i^T W + b) \le 0 \iff -y_i (x_i^T W + b) \ge 0$$. Độ lớn của đại lượng $$-y_i (x_i^T W + b)$$ tỉ lệ thuận với khoảng cách điểm vi phạm đi sâu vào sai miền quyết định.

### 1. Dạng tổng đại số

$$J_P(W, b) = -\sum_{i \in \mathcal{M}(W, b)} y_i (x_i^T W + b)$$

Biểu diễn tương đương dưới dạng hàm lồi chỉnh biên (Rectified/Hinge-like formulation) trên toàn bộ $$N$$ mẫu:

$$J_P(W, b) = \sum_{i=1}^N \max\left(0, -y_i(x_i^T W + b)\right)$$

### 2. Dạng vector hóa ma trận

Định nghĩa ma trận mặt nạ nhị phân đường chéo $$M \in \mathbb{R}^{N \times N}$$ để lọc các quan sát phân loại sai:

$$M = \mathrm{diag}(m_1, m_2, \dots, m_N), \quad \text{với } m_i = \begin{cases} 1 & \text{nếu } y_i(x_i^T W + b) \le 0 \\ 0 & \text{nếu } y_i(x_i^T W + b) > 0 \end{cases}$$

Định nghĩa ma trận đường chéo nhãn $$D_Y = \mathrm{diag}(Y) = \mathrm{diag}(y_1, \dots, y_N) \in \mathbb{R}^{N \times N}$$. Khi đó:

$$J_P(W, b) = -\mathbf{1}_N^T M D_Y (XW + \mathbf{1}_N b)$$

**Kiểm tra kích thước vô hướng:**

$$J_P(W, b) = -\underbrace{\mathbf{1}_N^T}_{(1 \times N)} \cdot \underbrace{M}_{(N \times N)} \cdot \underbrace{D_Y}_{(N \times N)} \cdot \underbrace{(XW + \mathbf{1}_N b)}_{(N \times 1)} \longrightarrow (1 \times 1)$$

Hàm mất mát $$J_P(W, b)$$ luôn trả về một giá trị vô hướng không âm: $$J_P \ge 0$$, và $$J_P = 0$$ khi và chỉ khi $$\mathcal{M} = \emptyset$$ (mọi điểm đều được phân loại đúng).

# 4. Cơ chế Học & Tối ưu hóa (Backward Pass / Gradient / Closed-form Solution)

## Suy dẫn Gradient và Dưới đạo hàm (Subgradient Derivation)

Hàm mục tiêu $$J_P$$ là một hàm tuyến tính từng đoạn (piecewise linear), do đó không khả vi tại các điểm nằm chính xác trên siêu phẳng ($$y_i(x_i^T W + b) = 0$$). Ta sử dụng khái niệm Dưới đạo hàm (Subgradient).

Xét đạo hàm riêng trên từng mẫu vi phạm $$i \in \mathcal{M}$$:

$$L_i(W, b) = -y_i (x_i^T W + b) = -y_i x_i^T W - y_i b$$

Lấy vi phân theo biến vector $$W$$ và biến vô hướng $$b$$:

$$\frac{\partial L_i}{\partial W} = -y_i x_i \in \mathbb{R}^{d \times 1}, \quad \frac{\partial L_i}{\partial b} = -y_i \in \mathbb{R}$$

Tổng hợp trên toàn bộ tập mẫu bị phân loại sai $$\mathcal{M}$$:

$$\nabla_W J_P = \sum_{i \in \mathcal{M}} \frac{\partial L_i}{\partial W} = -\sum_{i \in \mathcal{M}} y_i x_i$$

$$\nabla_b J_P = \sum_{i \in \mathcal{M}} \frac{\partial L_i}{\partial b} = -\sum_{i \in \mathcal{M}} y_i$$

**Biểu diễn dạng ma trận thông qua các mẫu vi phạm:**

Ký hiệu $$X_{\mathcal{M}} \in \mathbb{R}^{|\mathcal{M}| \times d}$$ và $$Y_{\mathcal{M}} \in \mathbb{R}^{|\mathcal{M}| \times 1}$$ là ma trận con và vector con tương ứng với các chỉ số trong $$\mathcal{M}$$:

$$\nabla_W J_P = -X_{\mathcal{M}}^T Y_{\mathcal{M}}$$

$$\nabla_b J_P = -\mathbf{1}_{|\mathcal{M}|}^T Y_{\mathcal{M}}$$

**Kiểm tra tính tương thích kích thước (Dimension Matching)**

$$\begin{aligned} \nabla_W J_P &= -\underbrace{X_{\mathcal{M}}^T}_{(d \times |\mathcal{M}|)} \cdot \underbrace{Y_{\mathcal{M}}}_{(|\mathcal{M}| \times 1)} = (d \times 1) \equiv \mathrm{shape}(W) \\ \nabla_b J_P &= -\underbrace{\mathbf{1}_{|\mathcal{M}|}^T}_{(1 \times |\mathcal{M}|)} \cdot \underbrace{Y_{\mathcal{M}}}_{(|\mathcal{M}| \times 1)} = (1 \times 1) \equiv \mathrm{shape}(b) \end{aligned}$$

## Lý do toán học không tồn tại Nghiệm đóng (Closed-form Solution)

Điều kiện tối ưu bậc một đòi hỏi tìm cực tiểu:

$$\nabla_W J_P = \mathbf{0} \iff \sum_{i \in \mathcal{M}} y_i x_i = \mathbf{0}$$

**Bản chất suy biến:** Tập hợp $$\mathcal{M}$$ là một hàm phụ thuộc gián đoạn vào chính biến số $$(W, b)$$. Khi tham số thay đổi, cấu trúc của tập $$\mathcal{M}$$ biến đổi nhảy bậc.

Mục tiêu của Perceptron là giải một hệ bất phương trình tuyến tính thuần nhất:

$$y_i (x_i^T W + b) > 0, \quad \forall i = 1, \dots, N$$

Đây là bài toán tìm điểm khả thi trong một nón lồi đa diện (Polyhedral Cone Feasibility Problem), không phải bài toán giải hệ phương trình tuyến tính dạng $$Aw = c$$. Phép nghịch đảo ma trận thuần túy không thể áp dụng cho hệ bất đẳng thức. Do đó, không tồn tại nghiệm đóng giải tích.

## Quy tắc học Perceptron (Perceptron Learning Rule - SGD Trực tuyến)

Áp dụng phương pháp hạ dưới đạo hàm ngẫu nhiên (Stochastic Subgradient Descent) với kích thước batch bằng $$1$$. Duyệt tuần tự từng mẫu $$(x_i, y_i)$$:

Nếu $$y_i (x_i^T W^{(t)} + b^{(t)}) > 0$$: Mẫu được phân loại đúng, giữ nguyên tham số:

$$W^{(t+1)} = W^{(t)}, \quad b^{(t+1)} = b^{(t)}$$

Nếu $$y_i (x_i^T W^{(t)} + b^{(t)}) \le 0$$: Mẫu bị phân loại sai, cập nhật ngược chiều dưới đạo hàm:

$$W^{(t+1)} = W^{(t)} - \eta \left(\frac{\partial L_i}{\partial W}\right) = W^{(t)} + \eta y_i x_i$$

$$b^{(t+1)} = b^{(t)} - \eta \left(\frac{\partial L_i}{\partial b}\right) = b^{(t)} + \eta y_i$$

Do tỷ lệ co giãn của toàn bộ phương trình không thay đổi tính đúng của phân lớp, ta chuẩn hóa chọn $$\eta = 1$$.

## Chứng minh Định lý hội tụ Novikoff (Novikoff's Mistake Bound Theorem)

Định lý Novikoff chứng minh rằng nếu tập dữ liệu khả phân tuyến tính, thuật toán Perceptron sẽ dừng lại sau một số bước hữu hạn.

**Giả thiết:**

Tồn tại vector siêu phẳng tối ưu mở rộng $$\tilde{W}^* = \begin{bmatrix} W^* \\ b^* \end{bmatrix}$$ với $$\Vert{}\tilde{W}^*\Vert{}_2 = 1$$ và lề hình học dương $$\gamma > 0$$ sao cho:

$$y_i (\tilde{x}_i^T \tilde{W}^*) \ge \gamma, \quad \forall i = 1, \dots, N$$

Tồn tại hằng số $$R > 0$$ sao cho bán kính bao của dữ liệu bị chặn:

$$\Vert{}\tilde{x}_i\Vert{}_2 \le R, \quad \forall i = 1, \dots, N$$

**Chứng minh:**

Khởi tạo $$\tilde{W}^{(0)} = \mathbf{0}$$. Giả sử thuật toán gặp lỗi phân loại và thực hiện cập nhật lần thứ $$k$$ tại mẫu $$(\tilde{x}_i, y_i)$$:

$$\tilde{W}^{(k)} = \tilde{W}^{(k-1)} + y_i \tilde{x}_i$$

Điều kiện xảy ra cập nhật là:

$$y_i (\tilde{x}_i^T \tilde{W}^{(k-1)}) \le 0$$

### Bước 1: Thiết lập chặn dưới cho tích vô hướng $$\tilde{W}^{(k)T} \tilde{W}^*$$

Nhân vô hướng hai vế của phương trình cập nhật với $$\tilde{W}^*$$:

$$\tilde{W}^{(k)T} \tilde{W}^* = (\tilde{W}^{(k-1)} + y_i \tilde{x}_i)^T \tilde{W}^* = \tilde{W}^{(k-1)T} \tilde{W}^* + y_i \tilde{x}_i^T \tilde{W}^*$$

Áp dụng giả thiết phân tách tuyến tính $$y_i \tilde{x}_i^T \tilde{W}^* \ge \gamma$$:

$$\tilde{W}^{(k)T} \tilde{W}^* \ge \tilde{W}^{(k-1)T} \tilde{W}^* + \gamma$$

Bằng phương pháp quy nạp từ $$\tilde{W}^{(0)} = \mathbf{0}$$, sau $$k$$ bước cập nhật (tương đương $$k$$ lần phạm lỗi):

$$\tilde{W}^{(k)T} \tilde{W}^* \ge k\gamma \quad (1)$$

### Bước 2: Thiết lập chặn trên cho bình phương chuẩn Euclid $$\Vert{}\tilde{W}^{(k)}\Vert{}_2^2$$

Tính chuẩn bình phương của vector cập nhật:

$$\Vert{}\tilde{W}^{(k)}\Vert{}_2^2 = \Vert{}\tilde{W}^{(k-1)} + y_i \tilde{x}_i\Vert{}_2^2 = \Vert{}\tilde{W}^{(k-1)}\Vert{}_2^2 + 2 y_i \tilde{x}_i^T \tilde{W}^{(k-1)} + y_i^2 \Vert{}\tilde{x}_i\Vert{}_2^2$$

Vì mẫu thứ $$i$$ bị phân loại sai nên $$y_i \tilde{x}_i^T \tilde{W}^{(k-1)} \le 0$$, và do $$y_i^2 = 1$$, $$\Vert{}\tilde{x}_i\Vert{}_2^2 \le R^2$$:

$$\Vert{}\tilde{W}^{(k)}\Vert{}_2^2 \le \Vert{}\tilde{W}^{(k-1)}\Vert{}_2^2 + R^2$$

Quy nạp từ $$\Vert{}\tilde{W}^{(0)}\Vert{}_2^2 = 0$$, sau $$k$$ lần cập nhật:

$$\Vert{}\tilde{W}^{(k)}\Vert{}_2^2 \le k R^2 \quad (2)$$

### Bước 3: Kết hợp qua bất đẳng thức Cauchy-Schwarz

Theo bất đẳng thức Cauchy-Schwarz:

$$(\tilde{W}^{(k)T} \tilde{W}^*)^2 \le \Vert{}\tilde{W}^{(k)}\Vert{}_2^2 \cdot \Vert{}\tilde{W}^*\Vert{}_2^2$$

Thay thế kết quả từ $$ (1) $$, $$ (2) $$ và điều kiện chuẩn hóa $$\Vert{}\tilde{W}^*\Vert{}_2 = 1$$:

$$(k\gamma)^2 \le \Vert{}\tilde{W}^{(k)}\Vert{}_2^2 \cdot 1 \le k R^2$$

Chia cả hai vế cho $$k > 0$$:

$$k^2 \gamma^2 \le k R^2 \iff k \le \frac{R^2}{\gamma^2}$$

**Kết luận:** Số lần phạm sai lầm tối đa $$k_{\max}$$ của Perceptron bị chặn trên:

$$k_{\max} \le \left\lfloor \frac{R^2}{\gamma^2} \right\rfloor$$

Thuật toán bắt buộc phải hội tụ sau hữu hạn bước.

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Tính khả phân tuyến tính và Hiện tượng dao động vô hạn (Cycling / Non-convergence)

**Dữ liệu không khả phân tuyến tính (Non-linearly Separable):** Nếu không tồn tại bất kỳ siêu phẳng nào phân tách triệt để hai lớp, định lý Novikoff mất hiệu lực do không tồn tại $$\gamma > 0$$.

**Hiện tượng chu kỳ:** Thuật toán Perceptron không có cơ chế tiệm cận điểm dừng tối ưu. Thay vào đó, vector trọng số $$\tilde{W}$$ sẽ liên tục biến đổi, nhảy qua lại giữa các trạng thái cấu hình siêu phẳng mà không bao giờ hội tụ (hiện tượng dao động vòng lặp vô hạn). Để xử lý trường hợp này trên thực tế, thuật toán bỏ phiếu (Pocket Algorithm) lưu trữ bộ trọng số có số lượng mẫu phân loại đúng lớn nhất trong bộ nhớ đệm qua từng vòng lặp.

## Dạng biểu diễn đối ngẫu (Dual Representation) & Hạt nhân hóa (Kernelization)

Theo quy tắc cập nhật Perceptron, vector trọng số mở rộng $$\tilde{W}$$ khởi tạo từ vector $$\mathbf{0}$$ là tổ hợp tuyến tính thuần túy của các vector dữ liệu mẫu:

$$\tilde{W} = \sum_{i=1}^N \alpha_i y_i \tilde{x}_i$$

Trong đó hệ số đối ngẫu $$\alpha_i = \eta \cdot c_i$$, với $$c_i \in \mathbb{N}$$ là số lần mẫu thứ $$i$$ bị mô hình phân loại sai trong suốt quá trình huấn luyện.

Thay biểu thức $$\tilde{W}$$ vào phương trình hàm quyết định cho một mẫu kiểm tra mới $$\tilde{x}$$:

$$f(x) = \mathrm{sgn}(\tilde{x}^T \tilde{W}) = \mathrm{sgn}\left( \tilde{x}^T \sum_{i=1}^N \alpha_i y_i \tilde{x}_i \right) = \mathrm{sgn}\left( \sum_{i=1}^N \alpha_i y_i \langle \tilde{x}_i, \tilde{x} \rangle \right)$$

**Hệ quả đại số:** Thuật toán có thể biểu diễn hoàn toàn thông qua ma trận Gram các tích vô hướng:

$$K_{ij} = \langle \tilde{x}_i, \tilde{x}_j \rangle = \tilde{x}_i^T \tilde{x}_j$$

Điều này cho phép thay thế trực tiếp tích vô hướng bằng một hàm nhân tái tạo (Kernel Trick) $$K(x_i, x_j) = \langle \phi(x_i), \phi(x_j) \rangle$$, mở rộng Perceptron từ một bộ phân loại tuyến tính sang Kernel Perceptron phân loại phi tuyến trong không gian Hilbert nhiều chiều mà không làm thay đổi cấu trúc đại số của thuật toán.

## Sự khác biệt hình học cốt lõi giữa Perceptron và Hard-Margin SVM

Mặc dù cùng tìm kiếm một siêu phẳng phân tách $$y_i(x_i^T W + b) > 0$$:

**Perceptron (Nghiệm không duy nhất):** Nghiệm của Perceptron phụ thuộc hoàn toàn vào thứ tự duyệt dữ liệu và điểm khởi tạo. Bất kỳ siêu phẳng nào thỏa mãn $$\mathcal{M} = \emptyset$$ (nằm hoàn toàn trong khe phân cách lề) đều lập tức làm dừng thuật toán, bất kể nó nằm sát rạt với một mẫu dữ liệu nào đó. Do đó, lề hình học đạt được $$\gamma_{\text{geom}} = \frac{\gamma}{\Vert{}W\Vert{}_2}$$ có thể vô cùng nhỏ, dẫn đến phương sai dự đoán (variance) lớn khi gặp nhiễu.

**Hard-Margin Support Vector Machine (Cực đại hóa lề hình học):** Thay vì dừng lại ở nghiệm khả thi đầu tiên, SVM giải bài toán tối ưu toàn phương lồi có ràng buộc:

$$\min_{W, b} \frac{1}{2} \Vert{}W\Vert{}_2^2 \quad \text{sao cho} \quad y_i(x_i^T W + b) \ge 1, \quad \forall i = 1, \dots, N$$

SVM tối đa hóa khoảng cách biên lề $$2/\Vert{}W\Vert{}_2$$, xác định một siêu phẳng phân tách duy nhất nằm chính giữa khoảng cách của các vector hỗ trợ (Support Vectors), tối ưu hóa cấu trúc rủi ro (Structural Risk Minimization) và triệt tiêu tính phụ thuộc vào thứ tự duyệt mẫu của Perceptron.