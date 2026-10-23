# I. Ma trận Hessian và khai triển Taylor bậc hai

Xét hàm mất mát khả vi liên tục hai lần:

$$
J:\mathbb{R}^d \rightarrow \mathbb{R}.
$$

## 1. Cấu trúc không gian và định nghĩa ma trận Hessian

**Vector tham số:**

$$
\theta =
\begin{bmatrix}
\theta_1 & \theta_2 & \cdots & \theta_d
\end{bmatrix}^{T}
\in \mathbb{R}^{d\times 1}.
$$

**Vector gradient (đạo hàm cấp một):**

$$
\nabla J(\theta)=g(\theta)=
\begin{bmatrix}
\frac{\partial J}{\partial \theta_1}\\
\frac{\partial J}{\partial \theta_2}\\
\vdots\\
\frac{\partial J}{\partial \theta_d}
\end{bmatrix}
\in \mathbb{R}^{d\times 1}.
$$

**Ma trận Hessian** \(H(\theta)\in\mathbb{R}^{d\times d}\) là ma trận các đạo hàm riêng cấp hai:

$$
H(\theta)=\nabla^2J(\theta)=
\begin{bmatrix}
\frac{\partial^2J}{\partial\theta_1^2}
& \frac{\partial^2J}{\partial\theta_1\partial\theta_2}
& \cdots
& \frac{\partial^2J}{\partial\theta_1\partial\theta_d}\\
\frac{\partial^2J}{\partial\theta_2\partial\theta_1}
& \frac{\partial^2J}{\partial\theta_2^2}
& \cdots
& \frac{\partial^2J}{\partial\theta_2\partial\theta_d}\\
\vdots & \vdots & \ddots & \vdots\\
\frac{\partial^2J}{\partial\theta_d\partial\theta_1}
& \frac{\partial^2J}{\partial\theta_d\partial\theta_2}
& \cdots
& \frac{\partial^2J}{\partial\theta_d^2}
\end{bmatrix}.
$$

### Tính chất hình học và đại số của Hessian

**Tính đối xứng (\(H=H^T\)):** theo định lý Schwarz (Clairaut), nếu các đạo hàm riêng cấp hai liên tục trên miền xác định thì thứ tự lấy vi phân không ảnh hưởng:

$$
\frac{\partial^2J}{\partial\theta_i\partial\theta_j}
=
\frac{\partial^2J}{\partial\theta_j\partial\theta_i},
\qquad \forall i,j\in\{1,\ldots,d\}.
$$

**Đo lường độ cong không gian (Curvature):**

Cho vector hướng đơn vị \(u\in\mathbb{R}^d\), với \(\|u\|_2=1\). Độ cong theo hướng \(u\) được biểu diễn bằng dạng toàn phương:

$$
\kappa_u=u^TH(\theta)u.
$$

**Điều kiện cực trị:** tại điểm dừng \(\theta^*\), ta có \(\nabla J(\theta^*)=0\).

- Nếu \(H(\theta^*)\succ0\) (xác định dương, mọi giá trị riêng \(\lambda_i>0\)), thì \(\theta^*\) là điểm cực tiểu cục bộ nghiêm ngặt.
- Nếu \(H(\theta^*)\) có cả giá trị riêng âm và dương, thì \(\theta^*\) là điểm yên ngựa (saddle point).
- Nếu \(H(\theta^*)\prec0\) (xác định âm, mọi giá trị riêng \(\lambda_i<0\)), thì \(\theta^*\) là điểm cực đại cục bộ nghiêm ngặt.

Nếu Hessian chỉ bán xác định hoặc có giá trị riêng bằng \(0\), riêng kiểm tra Hessian có thể chưa đủ để kết luận.

---

# II. Phương pháp Newton–Raphson đa biến (Multivariate Newton's Method)

Khác với Gradient Descent, vốn xấp xỉ cục bộ hàm số bằng một siêu phẳng (mô hình bậc nhất), Newton–Raphson xấp xỉ hàm số tại lân cận \(\theta_t\) bằng một mô hình bậc hai (quadratic model).

## 1. Chứng minh bước cập nhật Newton

Giả sử đang ở bước lặp \(t\), tại vị trí \(\theta_t\). Ta muốn tìm bước dịch chuyển

$$
\Delta\theta=\theta-\theta_t\in\mathbb{R}^{d\times1}
$$

sao cho mô hình cục bộ của \(J(\theta_t+\Delta\theta)\) đạt cực tiểu.

### Bước 1: Khai triển Taylor đa biến bậc hai

$$
J(\theta_t+\Delta\theta)
\approx m_t(\Delta\theta)
=
J(\theta_t)
+\nabla J(\theta_t)^T\Delta\theta
+\frac{1}{2}\Delta\theta^TH(\theta_t)\Delta\theta.
$$

Trong đó:

- \(J(\theta_t)\in\mathbb{R}\): hằng số vô hướng.
- \(\nabla J(\theta_t)^T\Delta\theta\in\mathbb{R}\): thành phần tuyến tính biểu diễn độ dốc.
- \(\frac{1}{2}\Delta\theta^TH(\theta_t)\Delta\theta\in\mathbb{R}\): thành phần toàn phương biểu diễn độ cong.

### Bước 2: Tìm \(\Delta\theta\) làm cực tiểu mô hình bậc hai

Các quy tắc vi phân vector–ma trận cơ bản:

$$
\nabla_x(c)=0,\qquad
\nabla_x(a^Tx)=a,\qquad
\nabla_x(x^TAx)=(A+A^T)x.
$$

Vì Hessian đối xứng, \(H=H^T\), nên

$$
\nabla_{\Delta\theta}
\left(\frac{1}{2}\Delta\theta^TH\Delta\theta\right)
=
\frac{1}{2}(H+H^T)\Delta\theta
=
H\Delta\theta.
$$

Do đó,

$$
\nabla_{\Delta\theta}m_t(\Delta\theta)
=
\nabla J(\theta_t)+H(\theta_t)\Delta\theta.
$$

### Bước 3: Giải điều kiện dừng bậc nhất (Stationary Condition)

$$
\nabla_{\Delta\theta}m_t(\Delta\theta)=0
\iff
\nabla J(\theta_t)+H(\theta_t)\Delta\theta=0.
$$

Suy ra hệ phương trình tuyến tính Newton:

$$
H(\theta_t)\Delta\theta=-\nabla J(\theta_t).
$$

### Bước 4: Suy ra nghiệm cập nhật

Nếu \(H(\theta_t)\) khả nghịch:

$$
\Delta\theta^*=-H(\theta_t)^{-1}\nabla J(\theta_t).
$$

Quy tắc cập nhật Newton thuần túy:

$$
\boxed{\theta_{t+1}=\theta_t-H(\theta_t)^{-1}\nabla J(\theta_t)}
$$

Trong triển khai thực tế, thường giải hệ \(H(\theta_t)\Delta\theta=-g_t\) thay vì tính nghịch đảo tường minh.

## 2. Tốc độ hội tụ bậc hai (Quadratic Convergence)

Khi ở đủ gần nghiệm tối ưu \(\theta^*\), nếu các giả thiết chính quy phù hợp được thỏa mãn và Hessian tại nghiệm xác định dương, sai số có thể thỏa mãn một chặn dạng:

$$
\|\theta_{t+1}-\theta^*\|
\leq M\|\theta_t-\theta^*\|^2,\qquad M>0.
$$

Sai số giảm rất nhanh khi đã ở gần nghiệm; trong điều kiện lý tưởng, số chữ số chính xác có thể tăng xấp xỉ gấp đôi sau mỗi bước lặp.

Nếu hàm mục tiêu là hàm toàn phương

$$
J(\theta)=\frac{1}{2}\theta^TA\theta-b^T\theta,
$$

với \(A\) đối xứng xác định dương, Newton thuần túy tìm được nghiệm tối ưu chính xác sau một bước lý tưởng, nếu phép giải hệ tuyến tính là chính xác. Kết quả này không phụ thuộc vào số điều kiện \(\kappa\) của \(A\), dù số điều kiện vẫn ảnh hưởng đến độ nhạy số và chi phí giải hệ.

## 3. Những hạn chế khiến Newton thuần túy khó dùng trong Deep Learning

- **Chi phí tính đạo hàm cấp hai:** Hessian \(H\in\mathbb{R}^{d\times d}\) có \(d^2\) phần tử. Tính và lưu trữ Hessian đầy đủ có thể rất tốn kém. Nếu tính đạo hàm trên toàn bộ \(N\) mẫu theo cách trực tiếp, chi phí có thể ở mức \(O(Nd^2)\), tùy cấu trúc mô hình và phương pháp tính.
- **Chi phí giải hệ hoặc nghịch đảo ma trận:** giải hệ \(H\Delta\theta=-g\) bằng phương pháp phân rã ma trận tổng quát có chi phí bậc \(O(d^3)\); lưu trữ Hessian cần \(O(d^2)\) bộ nhớ. Với \(d=10^7\), một ma trận Hessian đặc dùng số thực 32-bit cần khoảng \(4\times10^{14}\) byte, tức khoảng 400 TB theo đơn vị thập phân.
- **Bẫy điểm yên ngựa và cực đại:** nếu Hessian không xác định dương, nghiệm của mô hình bậc hai có thể là điểm yên ngựa hoặc cực đại thay vì cực tiểu. Bước Newton thuần túy không tự bảo đảm hướng đi giảm hàm mục tiêu. Các biến thể thực tế có thể dùng damping, trust region hoặc điều chỉnh Hessian.

---

# III. Nguyên lý Quasi-Newton và điều kiện secant

Để tận dụng thông tin về độ cong mà không phải tính đầy đủ Hessian hoặc giải hệ có chi phí lớn ở mỗi bước, các phương pháp Quasi-Newton xây dựng một xấp xỉ của Hessian hoặc nghịch đảo Hessian.

**Ý tưởng cốt lõi:** thay vì tính chính xác \(H_t^{-1}\), ta xây dựng dãy ma trận đối xứng \(B_t\approx H_t\), hoặc trực tiếp xấp xỉ nghịch đảo \(C_t\approx H_t^{-1}\), dựa trên sự thay đổi gradient giữa các bước lặp liên tiếp.

## 1. Thiết lập hai vector biến thiên

Tại bước \(t+1\), sau khi cập nhật từ \(\theta_t\) sang \(\theta_{t+1}\):

**Vector biến thiên vị trí (bước nhảy):**

$$
s_t=\theta_{t+1}-\theta_t\in\mathbb{R}^{d\times1}.
$$

**Vector biến thiên gradient:**

$$
y_t=\nabla J(\theta_{t+1})-\nabla J(\theta_t)=g_{t+1}-g_t
\in\mathbb{R}^{d\times1}.
$$

## 2. Chứng minh phương trình secant (The Secant Equation)

Khai triển Taylor bậc nhất của gradient quanh \(\theta_{t+1}\):

$$
g(\theta_t)\approx
g(\theta_{t+1})+
\nabla^2J(\theta_{t+1})(\theta_t-\theta_{t+1}).
$$

Chuyển vế và thay \(s_t,y_t\):

$$
y_t\approx H_{t+1}s_t.
$$

Ma trận xấp xỉ \(B_{t+1}\approx H_{t+1}\) được yêu cầu thỏa mãn quan hệ secant:

$$
\boxed{B_{t+1}s_t=y_t}.
$$

Nếu \(C_{t+1}=B_{t+1}^{-1}\approx H_{t+1}^{-1}\) là ma trận xấp xỉ nghịch đảo Hessian, ta có phương trình secant dạng nghịch đảo:

$$
\boxed{C_{t+1}y_t=s_t}.
$$

### Điều kiện cong (Curvature Condition)

Nhân vô hướng hai vế của \(B_{t+1}s_t=y_t\) với \(s_t^T\):

$$
s_t^TB_{t+1}s_t=s_t^Ty_t.
$$

Để một ma trận \(B_{t+1}\) đối xứng xác định dương có thể thỏa mãn quan hệ secant, điều kiện cần là

$$
\boxed{s_t^Ty_t>0}.
$$

Trong tối ưu hóa thực tế, điều kiện này thường được bảo đảm bởi bước tìm kiếm đường thẳng thỏa mãn điều kiện Wolfe mạnh (strong Wolfe conditions), dưới các giả thiết thích hợp. Nó không tự động đúng với mọi bước cập nhật.

# IV. Thuật toán BFGS (Broyden–Fletcher–Goldfarb–Shanno)

Phương trình secant

$$
C_{t+1}y_t=s_t
$$

gồm \(d\) phương trình tuyến tính, trong khi ma trận đối xứng \(C_{t+1}\) có \(\frac{d(d+1)}{2}\) phần tử độc lập. Vì vậy, hệ có thể có nhiều nghiệm.

BFGS chọn một cập nhật ma trận hạng hai (rank-2 update) thỏa mãn điều kiện secant và duy trì tính đối xứng xác định dương khi các điều kiện thích hợp được thỏa mãn.

## 1. Công thức cập nhật ma trận nghịch đảo BFGS

$$
\boxed{
C_{t+1}
=
(I-\rho_t s_ty_t^T)
C_t
(I-\rho_t y_ts_t^T)
+\rho_t s_ts_t^T
}
$$

Trong đó:

$$
\rho_t=\frac{1}{y_t^Ts_t}\in\mathbb{R}.
$$

Các kích thước:

- \(C_t\in\mathbb{R}^{d\times d}\): ma trận xấp xỉ nghịch đảo Hessian.
- \(I\in\mathbb{R}^{d\times d}\): ma trận đơn vị.
- \(I-\rho_t s_ty_t^T\in\mathbb{R}^{d\times d}\): ma trận vuông.
- \(s_t,y_t\in\mathbb{R}^{d\times1}\), còn \(\rho_t\) là vô hướng.

**Tính chất:** nếu \(C_t\succ0\) và \(s_t^Ty_t>0\), công thức BFGS duy trì \(C_{t+1}\succ0\). Điều này giúp giữ hướng tìm kiếm có tính chất giảm cục bộ khi kết hợp với điều kiện tìm kiếm đường thẳng phù hợp; tuy nhiên, BFGS không loại bỏ hoàn toàn mọi vấn đề liên quan đến điểm yên ngựa trong bài toán phi lồi.

Cập nhật BFGS đầy đủ thường có chi phí \(O(d^2)\) và bộ nhớ \(O(d^2)\), vì cần lưu ma trận \(C_t\). Nó tránh phải tính lại nghịch đảo Hessian đầy đủ từ đầu ở mỗi bước, nhưng vẫn không phù hợp khi \(d\) quá lớn.

---

# V. Thuật toán L-BFGS (Limited-Memory BFGS)

Mặc dù BFGS tránh được việc phải tính nghịch đảo Hessian đầy đủ từ đầu, nó vẫn cần lưu ma trận \(C_t\in\mathbb{R}^{d\times d}\), với chi phí bộ nhớ \(O(d^2)\). Với mô hình có hàng triệu tham số, chi phí này vẫn quá lớn.

L-BFGS giải quyết vấn đề bằng cách không lưu toàn bộ ma trận \(C_t\). Tại mỗi bước lặp \(t\), thuật toán chỉ lưu lịch sử của \(m\) cặp vector gần nhất, trong đó \(m\) thường nhỏ, chẳng hạn \(m\in[5,20]\):

$$
\mathcal{S}_t=\{(s_k,y_k)\}_{k=t-m}^{t-1}.
$$

Hướng tìm kiếm được tính từ các cặp vector này bằng thuật toán đệ quy hai vòng lặp (Two-Loop Recursion), với chi phí bộ nhớ \(O(md)\), tuyến tính theo \(d\) khi \(m\) được giữ cố định.

## 1. Cơ sở của thuật toán đệ quy hai vòng lặp (Two-Loop Recursion)

Đặt ma trận cơ sở ban đầu tại bước \(t\) là ma trận đường chéo co giãn đơn giản:

$$
C_t^{(0)}=\gamma_t I,
$$

với hệ số co giãn thường được chọn là

$$
\gamma_t=\frac{s_{t-1}^Ty_{t-1}}{y_{t-1}^Ty_{t-1}}.
$$

Hệ số \(\gamma_t\) cung cấp một tỉ lệ quy mô cho xấp xỉ nghịch đảo Hessian dựa trên cặp cập nhật gần nhất; đây là lựa chọn khởi tạo thực hành, không phải nói chung là nghịch đảo chính xác của giá trị riêng lớn nhất của Hessian.

Đặt toán tử

$$
V_k=I-\rho_k y_ks_k^T\in\mathbb{R}^{d\times d},
\qquad
\rho_k=\frac{1}{y_k^Ts_k}.
$$

Công thức BFGS có thể viết gọn:

$$
C_{k+1}=V_k^TC_kV_k+\rho_ks_ks_k^T.
$$

Khai triển đệ quy qua \(m\) bước, từ \(t-m\) đến \(t\), cho biểu thức:

$$
\begin{aligned}
C_t={}&
(V_{t-1}^T\cdots V_{t-m}^T)
C_t^{(0)}
(V_{t-m}\cdots V_{t-1})\\
&+\sum_{k=t-m}^{t-1}
\rho_k
(V_{t-1}^T\cdots V_{k+1}^T)
s_ks_k^T
(V_{k+1}\cdots V_{t-1}).
\end{aligned}
$$

Ta cần tính vector hướng

$$
r=C_tg_t.
$$

L-BFGS tính tích này bằng hai lượt duyệt các cặp vector, không cần tạo ma trận \(d\times d\).

## 2. Thuật toán chi tiết từng bước (Step-by-step Algorithmic Flow)

### Vòng lặp 1: Duyệt ngược thời gian (Backward Pass)

Duyệt \(i=t-1,t-2,\ldots,t-m\).

**Mục đích:** chiếu gradient \(g_t\) qua các cập nhật gần đây để thu được các hệ số vô hướng \(\alpha_i\).

Khởi tạo vector tạm:

$$
q=g_t\in\mathbb{R}^{d\times1}.
$$

Với mỗi \(i=t-1,t-2,\ldots,t-m\):

1. Tính hệ số vô hướng:

   $$
   \alpha_i=\rho_i(s_i^Tq)\in\mathbb{R}.
   $$

2. Cập nhật vector \(q\):

   $$
   q\leftarrow q-\alpha_i y_i
   \in\mathbb{R}^{d\times1}.
   $$

### Bước chuyển tiếp tại đáy đệ quy

Áp dụng ma trận cơ sở ban đầu \(C_t^{(0)}=\gamma_t I\):

$$
r=C_t^{(0)}q=\gamma_tq\in\mathbb{R}^{d\times1}.
$$

### Vòng lặp 2: Duyệt xuôi thời gian (Forward Pass)

Duyệt \(i=t-m,t-m+1,\ldots,t-1\).

**Mục đích:** tích lũy lại thông tin độ cong từ các cặp vector đã lưu.

Với mỗi \(i=t-m,t-m+1,\ldots,t-1\):

1. Tính hệ số vô hướng:

   $$
   \beta_i=\rho_i(y_i^Tr)\in\mathbb{R}.
   $$

2. Cập nhật vector tích lũy:

   $$
   r\leftarrow r+s_i(\alpha_i-\beta_i)
   \in\mathbb{R}^{d\times1}.
   $$

### Kết quả đầu ra

Sau hai vòng lặp, \(r\) xấp xỉ tích \(C_tg_t\) được tạo bởi chuỗi cập nhật BFGS từ các cặp vector đang lưu.

Hướng dịch chuyển:

$$
d_t=-r\approx-C_t\nabla J(\theta_t).
$$

Quy tắc cập nhật:

$$
\theta_{t+1}=\theta_t+\eta_td_t.
$$

Trong đó \(\eta_t\) là bước nhảy được xác định thông qua line search. Các điều kiện Wolfe phù hợp giúp bảo đảm điều kiện cong \(s_t^Ty_t>0\), cần thiết để duy trì tính xác định dương của xấp xỉ BFGS.

---

# VI. Bảng so sánh độ phức tạp toán học

| Phương pháp | Thông tin sử dụng | Bậc hội tụ (điều kiện phù hợp) | Chi phí tính toán mỗi bước | Chi phí bộ nhớ |
|---|---|---|---|---|
| Gradient Descent | Gradient \(\nabla J\) | Thường hội tụ tuyến tính trong trường hợp lồi mạnh với learning rate phù hợp; có thể chậm hơn trong các trường hợp khác | \(O(d)\) cho một gradient đã có | \(O(d)\) |
| Newton–Raphson | Gradient \(\nabla J\) và Hessian \(\nabla^2J\) | Bậc hai gần nghiệm dưới các giả thiết chính quy | Thường \(O(d^3)\) khi giải hệ tổng quát đặc; còn chi phí tính Hessian | \(O(d^2)\) |
| BFGS | Gradient \(\nabla J\), xấp xỉ \(H^{-1}\) | Siêu tuyến tính trong điều kiện phù hợp | \(O(d^2)\) | \(O(d^2)\) |
| L-BFGS | Gradient \(\nabla J\), \(m\) cặp \((s_k,y_k)\) | Hành vi hội tụ tốt; bảo đảm lý thuyết phụ thuộc giả thiết bài toán | \(O(md)\), với \(m\ll d\) | \(O(md)\) |

**Ghi chú:** độ phức tạp thực tế phụ thuộc cấu trúc Hessian, cách tính gradient, phương pháp giải hệ tuyến tính, line search và số cặp lịch sử \(m\). Các bậc hội tụ trong bảng là mô tả theo những điều kiện lý thuyết thích hợp, không phải bảo đảm đồng nhất cho mọi hàm mục tiêu.
