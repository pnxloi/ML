# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Tổng số lượng mẫu dữ liệu huấn luyện | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số chiều không gian đặc trưng đầu vào | Vô hướng | $$\mathbb{N}^*$$ |
| $$X$$ | Ma trận dữ liệu đầu vào | $$(N \times d)$$ | $$\mathbb{R}^{N \times d}$$ |
| $$Y$$ | Vector nhãn nhị phân mục tiêu | $$(N \times 1)$$ | $$\{-1, +1\}^N$$ |
| $$K$$ | Ma trận hạt nhân Gram đối xứng bán xác định dương ($$K_{ij} = k(x_i, x_j)$$) | $$(N \times N)$$ | $$\mathbb{S}_+^N$$ |
| $$\boldsymbol{\alpha}$$ | Vector nhân tử Lagrange toàn cục | $$(N \times 1)$$ | $$[0, C]^N \subset \mathbb{R}^{N \times 1}$$ |
| $$\boldsymbol{\alpha}_B$$ | Cặp biến Lagrange được chọn tối ưu tại bước hiện tại $$(\alpha_1, \alpha_2)^T$$ | $$(2 \times 1)$$ | $$[0, C]^2$$ |
| $$\boldsymbol{\alpha}_N$$ | Tập hợp $$(N-2)$$ biến Lagrange bị cố định | $$((N-2) \times 1)$$ | $$[0, C]^{N-2}$$ |
| $$Y_B$$ | Vector nhãn tương ứng của cặp biến tối ưu $$(y_1, y_2)^T$$ | $$(2 \times 1)$$ | $$\{-1, +1\}^2$$ |
| $$K_B$$ | Ma trận con hạt nhân giữa hai mẫu được chọn | $$(2 \times 2)$$ | $$\mathbb{S}_+^2$$ |
| $$E$$ | Vector sai số dự đoán toàn cục ($$E_i = f(x_i) - y_i$$) | $$(N \times 1)$$ | $$\mathbb{R}^{N \times 1}$$ |
| $$b$$ | Hệ số chệch (Bias) | $$(1 \times 1)$$ | $$\mathbb{R}$$ |
| $$C$$ | Siêu tham số phạt biên lề (Box constraint upper bound) | Vô hướng | $$\mathbb{R}^+$$ |
| $$\eta$$ | Hệ số độ cong bậc hai của bài toán con một chiều | Vô hướng | $$\mathbb{R}_{\ge 0}$$ |
| $$\zeta$$ | Hằng số ràng buộc tuyến tính của cặp biến tối ưu | Vô hướng | $$\mathbb{R}$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Phân hoạch hệ thống theo cặp biến hoạt động $$B = \{1, 2\}$$ và tập biến không đổi $$N_{\text{fix}} = \{3, 4, \dots, N\}$$:

$$\boldsymbol{\alpha} = \begin{bmatrix} \boldsymbol{\alpha}_B \\ \boldsymbol{\alpha}_N \end{bmatrix} = \begin{bmatrix} \alpha_1 \\ \alpha_2 \\ \hdashline \alpha_3 \\ \vdots \\ \alpha_N \end{bmatrix} \in \mathbb{R}^{N \times 1}, \quad Y = \begin{bmatrix} Y_B \\ Y_N \end{bmatrix} = \begin{bmatrix} y_1 \\ y_2 \\ \hdashline y_3 \\ \vdots \\ y_N \end{bmatrix} \in \{-1, +1\}^{N \times 1}$$

Ma trận Gram $$K$$ được phân rã thành các khối ma trận:

$$K = \begin{bmatrix} K_B & K_{BN} \\ K_{BN}^T & K_N \end{bmatrix} = \begin{bmatrix} K_{11} & K_{12} & \cdots & K_{1N} \\ K_{21} & K_{22} & \cdots & K_{2N} \\ \vdots & \vdots & \ddots & \vdots \\ K_{N1} & K_{N2} & \cdots & K_{NN} \end{bmatrix} \in \mathbb{S}_+^{N \times N}$$

Trong đó:

$$K_B = \begin{bmatrix} K_{11} & K_{12} \\ K_{21} & K_{22} \end{bmatrix} \in \mathbb{S}_+^2, \quad K_{BN} = \begin{bmatrix} K_{13} & \cdots & K_{1N} \\ K_{23} & \cdots & K_{2N} \end{bmatrix} \in \mathbb{R}^{2 \times (N-2)}$$

Vector sai số $$E$$ tại mỗi bước lặp:

$$E = \begin{bmatrix} E_1 \\ E_2 \\ \vdots \\ E_N \end{bmatrix} = \begin{bmatrix} f(x_1) - y_1 \\ f(x_2) - y_2 \\ \vdots \\ f(x_N) - y_N \end{bmatrix} \in \mathbb{R}^{N \times 1}$$

# 2. Quy trình tính toán (Forward Pass)

## Quy trình suy luận và tính toán giá trị hàm phân biệt

Tại mỗi trạng thái của vector tham số $$\boldsymbol{\alpha}$$ và hệ số chệch $$b$$, hàm phân biệt tuyến tính trong không gian tái tạo (RKHS) cho một vector kiểm tra $$x$$ có dạng:

$$f(x) = \sum_{j=1}^N \alpha_j y_j K(x_j, x) + b = \sum_{j \in \text{SV}} \alpha_j y_j k(x_j, x) + b$$

Tính toán đồng thời giá trị hàm phân biệt và sai số dự đoán trên toàn bộ $$N$$ điểm dữ liệu:

$$f(X) = (K \odot (Y \mathbf{1}_N^T)^T) \boldsymbol{\alpha} + b \mathbf{1}_N = K \mathrm{diag}(Y) \boldsymbol{\alpha} + b \mathbf{1}_N$$

Vector sai số toàn cục $$E \in \mathbb{R}^{N \times 1}$$:

$$E = f(X) - Y = K \mathrm{diag}(Y) \boldsymbol{\alpha} + b \mathbf{1}_N - Y$$

## Chiếu kích thước (Dimension Tracking)

$$\begin{aligned} f(X) &= \underbrace{K}_{(N \times N)} \cdot \underbrace{\mathrm{diag}(Y)}_{(N \times N)} \cdot \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} + \underbrace{b \mathbf{1}_N}_{(N \times 1)} \longrightarrow (N \times 1) \\ E &= \underbrace{f(X)}_{(N \times 1)} - \underbrace{Y}_{(N \times 1)} \longrightarrow (N \times 1) \end{aligned}$$

## Đánh giá điều kiện Karush-Kuhn-Tucker (KKT Evaluation)

Vector $$\boldsymbol{\alpha}$$ đạt nghiệm tối ưu toàn cục khi và chỉ khi mọi phần tử $$\alpha_i$$ thỏa mãn hệ điều kiện KKT đối ngẫu:

$$\begin{cases} \alpha_i = 0 &\implies y_i f(x_i) \ge 1 \iff y_i E_i \ge 0 \\ 0 < \alpha_i < C &\implies y_i f(x_i) = 1 \iff y_i E_i = 0 \\ \alpha_i = C &\implies y_i f(x_i) \le 1 \iff y_i E_i \le 0 \end{cases}$$

Quy trình chọn mẫu vi phạm KKT sử dụng độ dung sai số học $$\tau > 0$$ (thông thường $$\tau = 10^{-3}$$).

Một điểm $$i$$ bị coi là vi phạm KKT nếu:

$$(\alpha_i < C \text{ và } y_i E_i < -\tau) \quad \text{hoặc} \quad (\alpha_i > 0 \text{ và } y_i E_i > \tau)$$

# 3. Nguồn gốc Công thức & Hàm Mục tiêu Bài toán con (Objective / Loss Function Derivation)

## Bài toán Quy hoạch Toàn phương Đối ngẫu Toàn cục

Hàm mục tiêu đối ngẫu Wolfe của Support Vector Machine cần cực tiểu hóa:

$$\min_{\boldsymbol{\alpha}} \Psi(\boldsymbol{\alpha}) = \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K_{ij} - \sum_{i=1}^N \alpha_i$$

Thỏa mãn các ràng buộc:

$$\sum_{i=1}^N \alpha_i y_i = 0 \quad \text{và} \quad 0 \le \alpha_i \le C, \quad \forall i = 1, \dots, N$$

### Biểu diễn vector hóa toàn cục

$$\Psi(\boldsymbol{\alpha}) = \frac{1}{2} \boldsymbol{\alpha}^T \left( (Y Y^T) \odot K \right) \boldsymbol{\alpha} - \mathbf{1}_N^T \boldsymbol{\alpha}$$

Với:

$$Y^T \boldsymbol{\alpha} = 0, \quad \mathbf{0}_N \le \boldsymbol{\alpha} \le C \mathbf{1}_N$$

Kiểm tra kích thước vô hướng:

$$\Psi(\boldsymbol{\alpha}) = \frac{1}{2} \underbrace{\boldsymbol{\alpha}^T}_{(1 \times N)} \underbrace{\left( (Y Y^T) \odot K \right)}_{(N \times N)} \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} - \underbrace{\mathbf{1}_N^T}_{(1 \times N)} \underbrace{\boldsymbol{\alpha}}_{(N \times 1)} \longrightarrow (1 \times 1)$$

## Tách biến cho Bài toán con Hai biến (Two-variable Subproblem)

Cố định $$(N-2)$$ biến $$\{\alpha_3, \alpha_4, \dots, \alpha_N\}$$, hàm mục tiêu $$\Psi$$ được phân rã thành ba phần: phụ thuộc riêng vào cặp biến tối ưu $$\{\alpha_1, \alpha_2\}$$, phần tương tác chéo giữa cặp biến này với các biến cố định, và phần hằng số:

$$\begin{aligned} \Psi(\alpha_1, \alpha_2) &= \frac{1}{2} K_{11} y_1^2 \alpha_1^2 + \frac{1}{2} K_{22} y_2^2 \alpha_2^2 + y_1 y_2 K_{12} \alpha_1 \alpha_2 - (\alpha_1 + \alpha_2) \\ &\quad + y_1 \alpha_1 \sum_{j=3}^N y_j \alpha_j K_{1j} + y_2 \alpha_2 \sum_{j=3}^N y_j \alpha_j K_{2j} + \Psi_{\text{const}} \end{aligned}$$

Do $$y_1^2 = y_2^2 = 1$$, định nghĩa biến phụ trợ giá trị hàm phân biệt bỏ qua số hạng chệch $$b$$ và không chứa hai biến đang xét:

$$v_i = \sum_{j=3}^N y_j \alpha_j K_{ij} = f(x_i) - b - y_1 \alpha_1^{\text{old}} K_{1i} - y_2 \alpha_2^{\text{old}} K_{2i}, \quad i \in \{1, 2\}$$

Khi đó hàm mục tiêu của riêng $$\alpha_1$$ và $$\alpha_2$$:

$$\Psi(\alpha_1, \alpha_2) = \frac{1}{2} K_{11} \alpha_1^2 + \frac{1}{2} K_{22} \alpha_2^2 + s K_{12} \alpha_1 \alpha_2 - (\alpha_1 + \alpha_2) + y_1 \alpha_1 v_1 + y_2 \alpha_2 v_2 + \text{const}$$

Với $$s = y_1 y_2 \in \{-1, +1\}$$.

## Khử biến thông qua Ràng buộc Tuyến tính

Ràng buộc bình đẳng $$\sum_{i=1}^N \alpha_i y_i = 0$$ viết lại thành:

$$\alpha_1 y_1 + \alpha_2 y_2 = -\sum_{j=3}^N \alpha_j y_j = \zeta \quad (\zeta \text{ là hằng số})$$

Nhân cả hai vế với $$y_1$$:

$$\alpha_1 + s \alpha_2 = \gamma \implies \alpha_1 = \gamma - s \alpha_2$$

Trong đó:

$$\gamma = y_1 \zeta = \alpha_1^{\text{old}} + s \alpha_2^{\text{old}}$$

Thế biểu thức $$\alpha_1 = \gamma - s \alpha_2$$ vào $$\Psi(\alpha_1, \alpha_2)$$, hàm mục tiêu trở thành một hàm số duy nhất theo một biến $$\alpha_2$$:

$$\begin{aligned} \Phi(\alpha_2) &= \frac{1}{2} K_{11} (\gamma - s \alpha_2)^2 + \frac{1}{2} K_{22} \alpha_2^2 + s K_{12} (\gamma - s \alpha_2) \alpha_2 \\ &\quad - (\gamma - s \alpha_2 + \alpha_2) + y_1 (\gamma - s \alpha_2) v_1 + y_2 \alpha_2 v_2 + \text{const} \\ &= \frac{1}{2} \left( K_{11} + K_{22} - 2 K_{12} \right) \alpha_2^2 \\ &\quad + \left( -s \gamma K_{11} + s \gamma K_{12} + s - 1 - y_2 v_1 + y_2 v_2 \right) \alpha_2 + \text{const}' \end{aligned}$$

# 4. Cơ chế Học & Tối ưu hóa (Analytical Update, Clipping & Bias Derivation)

## Suy dẫn Nghiệm Chưa Cắt Cực trị (Unclipped Analytical Solution)

Định nghĩa hệ số độ cong bậc hai (Second-order directional curvature):

$$\eta = K_{11} + K_{22} - 2 K_{12} = \|\phi(x_1) - \phi(x_2)\|_{\mathcal{H}}^2$$

Lấy đạo hàm bậc nhất của $$\Phi(\alpha_2)$$ theo $$\alpha_2$$:

$$\frac{d\Phi}{d\alpha_2} = \eta \alpha_2 - s \gamma K_{11} + s \gamma K_{12} + s - 1 - y_2 v_1 + y_2 v_2$$

Sử dụng định nghĩa của $$v_1$$ và $$v_2$$:

$$\begin{aligned} v_1 - v_2 &= \left( f(x_1) - b - y_1 \alpha_1^{\text{old}} K_{11} - y_2 \alpha_2^{\text{old}} K_{12} \right) - \left( f(x_2) - b - y_1 \alpha_1^{\text{old}} K_{12} - y_2 \alpha_2^{\text{old}} K_{22} \right) \\ &= (f(x_1) - f(x_2)) - y_1 \alpha_1^{\text{old}} (K_{11} - K_{12}) - y_2 \alpha_2^{\text{old}} (K_{12} - K_{22}) \end{aligned}$$

Lưu ý rằng:

$$f(x_1) - f(x_2) = (E_1 + y_1) - (E_2 + y_2) = (E_1 - E_2) + (y_1 - y_2)$$

Và thay $$\gamma = \alpha_1^{\text{old}} + s \alpha_2^{\text{old}} = y_1(y_1 \alpha_1^{\text{old}} + y_2 \alpha_2^{\text{old}})$$:

$$-s \gamma (K_{11} - K_{12}) = -y_2 (y_1 \alpha_1^{\text{old}} + y_2 \alpha_2^{\text{old}}) (K_{11} - K_{12})$$

Triệt tiêu và rút gọn các số hạng đại số, ta thu được biểu thức vi phân:

$$\frac{d\Phi}{d\alpha_2} = \eta (\alpha_2 - \alpha_2^{\text{old}}) - y_2 (E_1 - E_2)$$

Giải phương trình đạo hàm bằng 0 ($$\frac{d\Phi}{d\alpha_2} = 0$$) để tìm điểm dừng cực trị:

$$\eta (\alpha_2^{\text{new, unclipped}} - \alpha_2^{\text{old}}) = y_2 (E_1 - E_2)$$

$$\alpha_2^{\text{new, unclipped}} = \alpha_2^{\text{old}} + \frac{y_2 (E_1 - E_2)}{\eta}$$

## Xác định Khoảng Khả thi Cắt xén $$[L, H]$$ (Clipping Interval)

Biến $$\alpha_2$$ bị chi phối đồng thời bởi ràng buộc hộp $$0 \le \alpha_2 \le C$$ và $$0 \le \alpha_1 \le C$$.

Vì $$\alpha_1 = \gamma - s \alpha_2$$, điều kiện $$0 \le \gamma - s \alpha_2 \le C$$ xác định biên cho $$\alpha_2$$.

### Trường hợp hai nhãn khác dấu ($$y_1 \neq y_2 \implies s = -1$$)

Phương trình ràng buộc: $$\alpha_1 - \alpha_2 = \gamma = \alpha_1^{\text{old}} - \alpha_2^{\text{old}}$$.

$$\alpha_1 \ge 0 \implies \alpha_2 + (\alpha_1^{\text{old}} - \alpha_2^{\text{old}}) \ge 0 \implies \alpha_2 \ge \alpha_2^{\text{old}} - \alpha_1^{\text{old}}$$

$$\alpha_1 \le C \implies \alpha_2 + (\alpha_1^{\text{old}} - \alpha_2^{\text{old}}) \le C \implies \alpha_2 \le C + \alpha_2^{\text{old}} - \alpha_1^{\text{old}}$$

Kết hợp với $$0 \le \alpha_2 \le C$$:

$$L = \max(0, \alpha_2^{\text{old}} - \alpha_1^{\text{old}}), \quad H = \min(C, C + \alpha_2^{\text{old}} - \alpha_1^{\text{old}})$$

### Trường hợp hai nhãn cùng dấu ($$y_1 = y_2 \implies s = +1$$)

Phương trình ràng buộc: $$\alpha_1 + \alpha_2 = \gamma = \alpha_1^{\text{old}} + \alpha_2^{\text{old}}$$.

$$\alpha_1 \le C \implies (\alpha_1^{\text{old}} + \alpha_2^{\text{old}}) - \alpha_2 \le C \implies \alpha_2 \ge \alpha_1^{\text{old}} + \alpha_2^{\text{old}} - C$$

$$\alpha_1 \ge 0 \implies (\alpha_1^{\text{old}} + \alpha_2^{\text{old}}) - \alpha_2 \ge 0 \implies \alpha_2 \le \alpha_1^{\text{old}} + \alpha_2^{\text{old}}$$

Kết hợp với $$0 \le \alpha_2 \le C$$:

$$L = \max(0, \alpha_1^{\text{old}} + \alpha_2^{\text{old}} - C), \quad H = \min(C, \alpha_1^{\text{old}} + \alpha_2^{\text{old}})$$

### Quy tắc cắt giá trị nghiệm (Projection onto feasible segment)

$$\alpha_2^{\text{new}} = \begin{cases} H & \text{nếu } \alpha_2^{\text{new, unclipped}} > H \\ \alpha_2^{\text{new, unclipped}} & \text{nếu } L \le \alpha_2^{\text{new, unclipped}} \le H \\ L & \text{nếu } \alpha_2^{\text{new, unclipped}} < L \end{cases}$$

## Cập nhật Biến thứ nhất $$\alpha_1$$

Sau khi xác định được $$\alpha_2^{\text{new}}$$, giá trị $$\alpha_1^{\text{new}}$$ được nội suy chính xác từ ràng buộc tuyến tính:

$$\alpha_1^{\text{new}} y_1 + \alpha_2^{\text{new}} y_2 = \alpha_1^{\text{old}} y_1 + \alpha_2^{\text{old}} y_2$$

Nhân hai vế với $$y_1$$:

$$\alpha_1^{\text{new}} = \alpha_1^{\text{old}} + s (\alpha_2^{\text{old}} - \alpha_2^{\text{new}})$$

## Cập nhật Hệ số Chệch $$b$$ và Bộ nhớ đệm Sai số (Error Cache)

Khi $$0 < \alpha_1^{\text{new}} < C$$, mẫu $$x_1$$ là một Free Support Vector, thỏa mãn điều kiện KKT chặt: $$f(x_1) = y_1$$.

Ta có:

$$f^{\text{new}}(x_1) = y_1 \alpha_1^{\text{new}} K_{11} + y_2 \alpha_2^{\text{new}} K_{12} + \sum_{j=3}^N y_j \alpha_j K_{1j} + b_1^{\text{new}} = y_1$$

Mặt khác, giá trị hàm trước cập nhật:

$$f^{\text{old}}(x_1) = y_1 \alpha_1^{\text{old}} K_{11} + y_2 \alpha_2^{\text{old}} K_{12} + \sum_{j=3}^N y_j \alpha_j K_{1j} + b^{\text{old}} = E_1 + y_1$$

Trừ hai phương trình:

$$b_1^{\text{new}} = b^{\text{old}} - E_1 - y_1 (\alpha_1^{\text{new}} - \alpha_1^{\text{old}}) K_{11} - y_2 (\alpha_2^{\text{new}} - \alpha_2^{\text{old}}) K_{12}$$

Tương tự, nếu $$0 < \alpha_2^{\text{new}} < C$$:

$$b_2^{\text{new}} = b^{\text{old}} - E_2 - y_1 (\alpha_1^{\text{new}} - \alpha_1^{\text{old}}) K_{12} - y_2 (\alpha_2^{\text{new}} - \alpha_2^{\text{old}}) K_{22}$$

Quy tắc cập nhật $$b$$:

$$b^{\text{new}} = \begin{cases} b_1^{\text{new}} & \text{nếu } 0 < \alpha_1^{\text{new}} < C \\ b_2^{\text{new}} & \text{nếu } 0 < \alpha_2^{\text{new}} < C \\ \frac{b_1^{\text{new}} + b_2^{\text{new}}}{2} & \text{nếu cả } \alpha_1^{\text{new}}, \alpha_2^{\text{new}} \text{ đều chạm biên } \{0, C\} \end{cases}$$

Cập nhật sai số cho toàn bộ các phần tử $$k = 1, \dots, N$$:

$$E_k^{\text{new}} = E_k^{\text{old}} + y_1 (\alpha_1^{\text{new}} - \alpha_1^{\text{old}}) K_{1k} + y_2 (\alpha_2^{\text{new}} - \alpha_2^{\text{old}}) K_{2k} + (b^{\text{new}} - b^{\text{old}})$$

## Chiến lược Heuristics Lựa chọn Cặp biến

Để tối đa hóa tốc độ suy giảm của hàm mục tiêu sau mỗi bước lặp:

### Heuristic thứ nhất (Chọn $$\alpha_1$$ - Vòng lặp ngoài)

Ưu tiên duyệt qua các biến phi biên lề (Non-bound examples: $$0 < \alpha_i < C$$) vi phạm điều kiện KKT. Nếu không còn mẫu phi biên lề nào vi phạm, thuật toán duyệt qua toàn bộ tập dữ liệu để tìm bất kỳ biến nào vi phạm.

### Heuristic thứ hai (Chọn $$\alpha_2$$ - Vòng lặp trong)

Sau khi đã chọn được $$\alpha_1$$, bước nhảy $$\Delta \alpha_2$$ tỉ lệ thuận với sai số $$|E_1 - E_2|$$. Ta chọn chỉ số $$2$$ tối đa hóa khoảng cách sai số:

$$j^* = \arg\max_j |E_1 - E_j|$$

Nếu bước nhảy này không làm thay đổi đáng kể hàm mục tiêu, duyệt tuần tự qua các mẫu non-bound; nếu vẫn thất bại, duyệt qua toàn bộ tập mẫu.

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Tính Tối thiểu Tuyệt đối của Bài toán Con Hai Biến (Why Two Variables?)

Ràng buộc bình đẳng đại số $$Y^T \boldsymbol{\alpha} = \sum_{i=1}^N y_i \alpha_i = 0$$ tạo thành một siêu phẳng $$(N-1)$$ chiều đi qua gốc tọa độ.

Nếu chỉ tối ưu hóa một biến đơn lẻ $$\alpha_k$$ và giữ cố định $$(N-1)$$ biến còn lại:

$$y_k \alpha_k = -\sum_{j \neq k} y_j \alpha_j \implies \alpha_k = -y_k \sum_{j \neq k} y_j \alpha_j$$

Giá trị của $$\alpha_k$$ bị khóa cứng hoàn toàn thành một giá trị xác định bất biến. Số bậc tự do của hệ bằng $$0$$.

Do đó, số lượng biến tối thiểu cần thiết để tạo ra ít nhất 1 bậc tự do chuyển động trên đa tạp khả thi thỏa mãn ràng buộc bình đẳng là đúng 2 biến.

## Hình học Không gian của Ràng buộc Hộp và Đoạn thẳng Khả thi

Miền khả thi của bài toán con hai chiều là giao của hình vuông Euclid $$[0, C] \times [0, C]$$ với đường thẳng affine $$y_1 \alpha_1 + y_2 \alpha_2 = \zeta$$:

$$\Omega = \{\boldsymbol{\alpha}_B \in \mathbb{R}^2 \mid 0 \le \alpha_1 \le C, \; 0 \le \alpha_2 \le C, \; \alpha_1 + s \alpha_2 = \gamma\}$$

Đây là một đoạn thẳng đóng 1 chiều (Line Segment) nằm trong không gian $$\mathbb{R}^2$$.

Khi $$s = -1$$ ($$y_1 \neq y_2$$), đoạn thẳng song song với đường phân giác góc phần tư thứ nhất ($$\alpha_1 - \alpha_2 = \gamma$$).

Khi $$s = +1$$ ($$y_1 = y_2$$), đoạn thẳng vuông góc với đường phân giác góc phần tư thứ nhất ($$\alpha_1 + \alpha_2 = \gamma$$).

Điểm cực trị chưa cắt $$\alpha_2^{\text{new, unclipped}}$$ là đỉnh của parabol $$\Phi(\alpha_2)$$. Phép cắt (clipping) chính là phép chiếu trực giao Euclid của điểm đỉnh parabol lên đoạn thẳng đóng $$[L, H]$$. Do $$\Phi$$ là hàm lồi, giá trị nhỏ nhất của $$\Phi$$ trên tập lồi đóng $$[L, H]$$ luôn đạt được tại điểm chiếu này.

## Xử lý Trường hợp Suy biến Độ cong ($$\eta \le 0$$)

Hệ số độ cong $$\eta = K_{11} + K_{22} - 2 K_{12} = \|\phi(x_1) - \phi(x_2)\|_{\mathcal{H}}^2 \ge 0$$ theo tính chất của không gian tiền Hilbert. Tuy nhiên, trong thực tế tính toán số học hoặc với một số hàm nhân đặc thù, có thể xảy ra:

**Trường hợp $$\eta = 0$$:** Xảy ra khi $$\phi(x_1) = \phi(x_2)$$ (hai mẫu dữ liệu trùng tọa độ trong không gian đặc trưng nhưng có thể cùng hoặc khác nhãn). Đạo hàm bậc hai triệt tiêu hoàn toàn, $$\Phi(\alpha_2)$$ trở thành một hàm tuyến tính (đường thẳng dốc).

**Trường hợp $$\eta < 0$$:** Có thể xuất hiện khi ma trận hạt nhân bị mất tính xác định dương do sai số làm tròn số học dấu phẩy động (Floating-point precision underflow). Hàm mục tiêu trở thành một parabol lõm, có điểm cực đại thay vì cực tiểu.

### Cơ chế giải quyết chính xác bằng giải tích

Khi $$\eta \le 0$$, cực tiểu của $$\Phi(\alpha_2)$$ trên đoạn đóng $$[L, H]$$ bắt buộc phải nằm tại một trong hai điểm mút biên $$L$$ hoặc $$H$$. Thuật toán đánh giá trực tiếp giá trị hàm mục tiêu tại hai đầu mút:

$$\Psi(L) = \Phi(L) \quad \text{và} \quad \Psi(H) = \Phi(H)$$

Nếu $$\Psi(L) < \Psi(H) - \epsilon \implies \alpha_2^{\text{new}} = L$$.

Nếu $$\Psi(H) < \Psi(L) - \epsilon \implies \alpha_2^{\text{new}} = H$$.

Nếu $$|\Psi(L) - \Psi(H)| \le \epsilon \implies \alpha_2^{\text{new}} = \alpha_2^{\text{old}}$$ (giữ nguyên, không cập nhật).

## Định lý Hội tụ Osuna (Osuna's Theorem) & Sự triệt tiêu Ma trận Nghịch đảo

**Bản chất của các thuật toán QP truyền thống:** Giải hệ phương trình KKT bậc $$N$$ đòi hỏi lưu trữ ma trận Gram kích thước $$(N \times N)$$ và thực hiện phép nghịch đảo hoặc phân rã Cholesky tại mỗi bước lặp với độ phức tạp không gian $$\mathcal{O}(N^2)$$ và thời gian $$\mathcal{O}(N^3)$$.

**Định lý Hội tụ Phân rã Osuna (1997):** Một bài toán quy hoạch toàn phương lồi lớn có thể được giải bằng cách chia nhỏ thành chuỗi các bài toán con lồi có kích thước cố định. Miễn là mỗi bài toán con tối ưu hóa ít nhất một biến vi phạm điều kiện KKT nghiêm ngặt, hàm mục tiêu toàn cục $$\Psi(\boldsymbol{\alpha})$$ sẽ đơn điệu giảm nghiêm ngặt:

$$\Psi(\boldsymbol{\alpha}^{(t+1)}) < \Psi(\boldsymbol{\alpha}^{(t)})$$

Và thuật toán được bảo đảm hội tụ tiệm cận về nghiệm tối ưu toàn cục duy nhất của bài toán SVM đối ngẫu sau một số hữu hạn bước lặp.

**Tính ưu việt giải tích của SMO:** Bằng việc thu giảm kích thước bài toán con về đúng $$B = 2$$, nghiệm tối ưu của bài toán con được giải hoàn toàn bằng công thức giải tích đóng tường minh (Closed-form Analytical Solution). SMO triệt tiêu hoàn toàn nhu cầu đảo ma trận ma trận, đưa độ phức tạp bộ nhớ về $$\mathcal{O}(N)$$ (chỉ cần lưu vector $$\boldsymbol{\alpha}$$ và mảng sai số $$E$$), biến việc huấn luyện SVM trên tập dữ liệu hàng trăm nghìn mẫu từ bất khả thi về mặt số học thành bài toán khả thi.