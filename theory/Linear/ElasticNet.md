Elastic Net là phương pháp hồi quy kết hợp đồng thời cả Chính quy hóa $$L_1$$ (Lasso) và $$L_2$$ (Ridge) trong cùng một hàm mục tiêu. Phương pháp này được ra đời để khắc phục các hạn chế bẩm sinh của Lasso (như việc chọn ngẫu nhiên một đặc trưng trong nhóm các đặc trưng có độ tương quan cao, hoặc giới hạn chọn tối đa $$N$$ biến khi số chiều $$d > N$$).

Dưới đây là toàn bộ giải phẫu toán học về ma trận, hàm mục tiêu, nguồn gốc và cơ chế tối ưu của Elastic Net.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

Nguyên tắc bất di bất dịch trong các mô hình Regularization tiếp tục được duy trì: chỉ phạt ma trận trọng số $$W$$, tuyệt đối không phạt hệ số chệch $$b$$.

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| $$X$$ | Ma trận đặc trưng đầu vào | $$(N \times d)$$ | $$N$$ mẫu (hàng), $$d$$ đặc trưng (cột). |
| $$Y, \hat{Y}$$ | Vector nhãn thực tế & dự đoán | $$(N \times 1)$$ | Cột chứa $$N$$ giá trị mục tiêu / dự đoán. |
| $$W$$ | Vector trọng số (Weights) | $$(d \times 1)$$ | $$W = [w_1, w_2, \dots, w_d]^T$$ — chịu tác động đồng thời bởi cả $$L_1$$ và $$L_2$$. |
| $$b$$ | Hệ số chệch (Bias / Intercept) | $$(1 \times 1)$$ | Hằng số tự do $$w_0$$, không chịu phạt. |
| $$\lambda$$ | Hệ số phạt tổng thể | $$(1 \times 1)$$ | Số thực không âm ($$\lambda \ge 0$$), điều chỉnh cường độ chính quy hóa chung. |
| $$\rho$$ (hoặc $$\alpha$$) | Tỷ lệ pha trộn (Mixing parameter) | $$(1 \times 1)$$ | Giá trị trong đoạn $$[0, 1]$$, quyết định tỷ trọng giữa $$L_1$$ và $$L_2$$. |

## 2. Quy trình tính toán (Forward Pass)

Bước tính dự đoán đầu ra của Elastic Net hoàn toàn là phép nhân tuyến tính chuẩn:

$$
\hat{Y} = XW + b
$$

Chiếu kích thước: $$(N \times d) \cdot (d \times 1) + (1 \times 1)_{\text{broadcast}} \rightarrow (N \times 1)$$.

## 3. Hàm mục tiêu (Objective Function) & Nguồn gốc Cấu trúc

### 3.1. Biểu thức Hàm mục tiêu

Hàm mục tiêu của Elastic Net là sự cộng gộp tuyến tính giữa hàm mất mát MSE, thành phần phạt $$L_1$$ (kiểm soát tính thưa / lựa chọn đặc trưng) và thành phần phạt $$L_2$$ (ổn định trọng số / xử lý đa cộng tuyến):

$$
J(W, b) = \underbrace{\frac{1}{2N} \Vert XW + b - Y \Vert_2^2}_{\text{MSE Loss}} + \underbrace{\lambda \left( \rho \Vert W \Vert_1 + \frac{1 - \rho}{2} \Vert W \Vert_2^2 \right)}_{\text{Elastic Net Penalty: } \rho L_1 + (1-\rho)L_2}
$$

Biểu diễn dưới dạng tổng phần tử chi tiết:

$$
J(W, b) = \frac{1}{2N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2 + \lambda \left( \rho \sum_{j=1}^{d} |w_j| + \frac{1 - \rho}{2} \sum_{j=1}^{d} w_j^2 \right)
$$

Ý nghĩa của tham số pha trộn $$\rho$$:

- Khi $$\rho = 1$$: Hàm mục tiêu trở thành hoàn toàn Lasso ($$L_1$$).
- Khi $$\rho = 0$$: Hàm mục tiêu trở thành hoàn toàn Ridge ($$L_2$$).
- Khi $$0 < \rho < 1$$: Kết hợp lai giữa hai hình thức.

### 3.2. Nguồn gốc của Elastic Net (Bài toán Ràng buộc & Tiên nghiệm Bayes)

**Nguồn gốc 1: Tối ưu hóa có Ràng buộc hình học giao thoa (Convex Combination of Constraints)**

Elastic Net xuất phát từ bài toán cực tiểu hóa MSE với ràng buộc kết hợp cả chuẩn $$L_1$$ và $$L_2$$ không vượt quá một hằng số $$C$$:

$$
\min_{W, b} \frac{1}{2N} \Vert XW + b - Y \Vert_2^2 \quad \text{thỏa mãn:} \quad \rho \Vert W \Vert_1 + (1 - \rho) \frac{\Vert W \Vert_2^2}{2} \le C
$$

Miền hình học ràng buộc của Elastic Net là một dạng hình cầu đa diện có các góc bị "vát phẳng" nhưng vẫn giữ được các đỉnh nhọn trên trục tọa độ, cho phép vừa triệt tiêu được trọng số về $$0$$ vừa tạo sự mượt mà khi các đặc trưng có độ tương quan lớn.

**Nguồn gốc 2: Tiên nghiệm Bayes hỗn hợp (Combined Prior)**

Dưới góc nhìn thống kê Bayes (MAP), Elastic Net tương ứng với việc giả định vector trọng số $$W$$ tuân theo một phân phối xác suất tiên nghiệm kết hợp tích chập giữa Phân phối Laplace (cho $$L_1$$) và Phân phối Gaussian (cho $$L_2$$).

## 4. Cơ chế Tối ưu & Thuật toán Cập nhật (Coordinate Descent)

Giống như Lasso, vì chứa chuẩn $$L_1$$ ($$|w_j|$$), hàm mục tiêu của Elastic Net không khả vi tại các điểm $$w_j = 0$$, do đó không có nghiệm đóng tổng quát dưới dạng nhân nghịch đảo ma trận thông thường. Phương pháp tối ưu tiêu chuẩn là Coordinate Descent (Hạ theo tọa độ) kết hợp với Toán tử Ngưỡng mềm (Soft-Thresholding).

**Chứng minh Công thức Cập nhật Từng Tọa độ $$w_j$$:**

Cố định toàn bộ các trọng số khác $$w_{k \neq j}$$ và hệ số $$b$$, ta tách phần dư bộ phận chưa giải thích được bằng đặc trưng thứ $$j$$:

$$
R^{(-j)} = Y - \left( b + X_{:, -j} W_{-j} \right) \quad \in \mathbb{R}^{N \times 1}
$$

Xét hàm mục tiêu riêng theo biến $$w_j$$:

$$
J(w_j) = \frac{1}{2N} \Vert X_{:, j} w_j - R^{(-j)} \Vert_2^2 + \lambda \rho |w_j| + \frac{\lambda (1 - \rho)}{2} w_j^2 + \text{const}
$$

Lấy đạo hàm dưới (Subgradient) theo $$w_j$$ và cho triệt tiêu bằng $$0$$:

$$
\underbrace{\left( \frac{1}{N} X_{:, j}^T X_{:, j} \right)}_{z_j} w_j - \underbrace{\left( \frac{1}{N} X_{:, j}^T R^{(-j)} \right)}_{\rho_j} + \lambda(1-\rho) w_j + \lambda \rho \cdot \partial |w_j| \ni 0
$$

$$
\implies \Big( z_j + \lambda(1-\rho) \Big) w_j = \rho_j - \lambda \rho \cdot \partial |w_j|
$$

Giải phương trình biện luận theo các trường hợp của $$\rho_j$$ (tương tự như Lasso nhưng có thêm hệ số điều chỉnh mẫu số do $$L_2$$ mang lại), ta thu được Công thức Cập nhật Chuẩn của Elastic Net:

$$
w_j = \frac{\mathcal{S}\left( \rho_j, \lambda \rho \right)}{z_j + \lambda(1 - \rho)} = \frac{\mathrm{sign}(\rho_j) \cdot \max\left(0, |\rho_j| - \lambda \rho\right)}{z_j + \lambda(1 - \rho)}
$$

Trong đó:

- $$z_j = \frac{1}{N} \Vert X_{:, j} \Vert_2^2$$ là bình phương độ dài cột đặc trưng thứ $$j$$.
- $$\rho_j = \frac{1}{N} X_{:, j}^T R^{(-j)}$$ là độ tương quan giữa cột đặc trưng $$j$$ và phần dư.
- $$\mathcal{S}(\rho_j, \lambda \rho)$$ là toán tử ngưỡng mềm từ phần $$L_1$$.

Mẫu số $$z_j + \lambda(1-\rho)$$ mang bản chất ổn định của phần $$L_2$$ (giúp tránh chia cho giá trị quá nhỏ khi $$z_j$$ tiến về $$0$$).

## 5. Tại sao Elastic Net giải quyết được các điểm yếu của Lasso?

**Hiệu ứng nhóm (Group Effect) khi các đặc trưng tương quan mạnh:**

- **Hạn chế của Lasso:** Nếu có một nhóm các đặc trưng có độ tương quan tuyến tính rất cao với nhau, Lasso có xu hướng chọn ngẫu nhiên duy nhất một đặc trưng trong nhóm đó và triệt tiêu các đặc trưng còn lại về $$0$$ một cách bất định.
- **Khắc phục của Elastic Net:** Thành phần $$L_2$$ trong Elastic Net có xu hướng đẩy các trọng số của các đặc trưng có độ tương quan mạnh lại gần nhau (chia sẻ hệ số), giúp mô hình giữ lại hoặc loại bỏ cả một cụm đặc trưng có ý nghĩa tương đương, mang lại tính ổn định cao hơn rất nhiều trong thực tế.

**Vượt qua giới hạn chọn mẫu khi số chiều $$d > N$$:**

- **Hạn chế của Lasso:** Do đặc thù hình học của mặt đa diện $$L_1$$, khi số chiều đặc trưng $$d$$ lớn hơn số mẫu $$N$$, Lasso tối đa chỉ có thể chọn ra đúng $$N$$ biến khác $$0$$ rồi dừng lại (bão hòa nghiệm).
- **Khắc phục của Elastic Net:** Nhờ có thêm thành phần $$L_2$$ (giúp ma trận luôn khả nghịch và không bị giới hạn số lượng biến), Elastic Net có thể chọn ra hơn $$N$$ biến nếu chúng thực sự mang lại thông tin hữu ích cho mô hình.