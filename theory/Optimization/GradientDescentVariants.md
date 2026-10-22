# Khung toán học thống nhất (Unified Optimization Framework)

Mọi thuật toán Gradient Descent bậc một cập nhật tham số \(\theta \in \mathbb{R}^d\) tại bước \(t\) đều có thể quy về phương trình đại số ma trận dạng tổng quát:

$$
\theta_{t+1} = \theta_t - \eta D_t^{-1}m_t
$$

Trong đó:

- \(\theta_t \in \mathbb{R}^{d \times 1}\): vector tham số tại thời điểm \(t\).
- \(g_t = \nabla_\theta J(\theta_t) \in \mathbb{R}^{d \times 1}\): vector gradient tức thời.
- \(m_t \in \mathbb{R}^{d \times 1}\): vector động lượng (First Moment) — định hướng di chuyển tổng hợp từ lịch sử các gradient.
- \(D_t \in \mathbb{R}^{d \times d}\): ma trận tiền điều kiện đường chéo (Diagonal Preconditioner / Second Moment) — co giãn bước nhảy riêng biệt cho từng tọa độ, thường có dạng
  \[
  D_t = \operatorname{diag}\left(\sqrt{v_t} + \epsilon\right),
  \]
  với \(v_t \in \mathbb{R}^{d \times 1}\).

## Mô hình kiểm nghiệm chuẩn (Canonical Quadratic Model)

Để chứng minh cơ chế hội tụ và triệt tiêu dao động, ta xét hàm mất mát bậc hai đa biến với điểm cực tiểu tại \(\theta^* = 0\):

$$
J(\theta) = \frac{1}{2}\theta^T A\theta
\quad \implies \quad
\nabla J(\theta) = A\theta
$$

với \(A \in \mathbb{R}^{d \times d}\) là ma trận Hessian đối xứng, xác định dương (\(A = A^T \succ 0\)).

Gọi \(\lambda_{\max}\) và \(\lambda_{\min}\) lần lượt là giá trị riêng lớn nhất và nhỏ nhất của \(A\).

- **Số điều kiện (Condition Number):**
  \[
  \kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1.
  \]
- Khi \(\kappa \gg 1\), bề mặt hàm mất mát tạo thành hình hẻm vực (ravine): dốc đứng theo phương của \(\lambda_{\max}\) nhưng phẳng theo phương của \(\lambda_{\min}\). SGD thông thường sẽ dao động liên tục giữa hai vách hẻm mà khó tiến nhanh về đáy.

Mỗi thuật toán dưới đây được phân tích theo bốn bước nhất quán:

1. **Bài toán đặt ra (Problem Formulation):** hạn chế hình học mà thuật toán tiền nhiệm gặp phải.
2. **Mô hình hóa toán học (Mathematical Modeling):** định nghĩa \(m_t\) và \(D_t\).
3. **Chứng minh và cơ chế hoạt động (Step-by-step Derivation):** khai triển hồi quy và phân tích động lực học.
4. **Quy tắc cập nhật chuẩn (Update Rule).**

---

## 1. SGD with Momentum (Polyak, 1964)

### 1.1. Bài toán đặt ra

Trong địa hình hẻm vực (\(\kappa \gg 1\)), vector gradient \(g_t\) có thể đổi hướng liên tục theo phương dốc lớn. SGD thuần túy mất nhiều bước để triệt tiêu các dao động ngang này thay vì tịnh tiến dọc theo đáy hẻm.

### 1.2. Mô hình hóa toán học

Ta đặt ma trận tiền điều kiện là ma trận đơn vị \(D_t = I\), nhưng xây dựng \(m_t\) (ký hiệu vận tốc \(v_t\) trong quy tắc cập nhật bên dưới) thông qua cơ chế tích lũy gradient có trọng số giảm theo hàm mũ:

$$
\begin{cases}
m_t = \beta m_{t-1} + g_t, & \beta \in [0,1),\\
D_t = I.
\end{cases}
$$

### 1.3. Chứng minh cơ chế hoạt động

#### Bước 1: Khai triển đệ quy (Unrolling Recursion)

Khai triển \(m_t\) lùi dần về \(t=1\), với giả thiết \(m_0=0\):

$$
\begin{aligned}
m_1 &= g_1,\\
m_2 &= \beta m_1 + g_2 = \beta g_1 + g_2,\\
m_3 &= \beta m_2 + g_3 = \beta^2 g_1 + \beta g_2 + g_3.
\end{aligned}
$$

Tổng quát hóa cho bước \(t\):

$$
m_t = \sum_{\tau=1}^{t}\beta^{t-\tau}g_\tau.
$$

#### Bước 2: Phân tích triệt tiêu dao động và tăng tốc

Chiếu \(g_\tau\) lên hai hướng trực giao của không gian tham số.

**Hướng dao động (đổi dấu liên tục):** giả sử gradient dao động tuần hoàn \(g_\tau=(-1)^\tau u\). Với \(\beta\) nằm trong khoảng \(0<\beta<1\), các thành phần liên tiếp trái dấu được giảm bớt khi cộng có trọng số:

$$
m_t^{\text{oscillate}}
=
\sum_{\tau=1}^{t}\beta^{t-\tau}(-1)^\tau u.
$$

Tổng này không nhất thiết tiến về \(0\) tại mọi bước \(t\); với chuỗi dao động đều, nó tiến tới một dao động có biên độ bị giảm, thay vì được triệt tiêu tuyệt đối.

**Hướng dốc đáy hẻm (ổn định, cùng dấu):** giả sử gradient không đổi \(g_\tau \approx \bar g\):

$$
m_t^{\text{consistent}}
\approx
\bar g\sum_{k=0}^{t-1}\beta^k
=
\bar g\frac{1-\beta^t}{1-\beta}.
$$

Khi \(t\to\infty\):

$$
m_t \to \frac{1}{1-\beta}\bar g.
$$

**Kết quả:** trong trường hợp gradient ổn định, độ lớn tổng tích lũy của \(m_t\) đạt hệ số \(\frac{1}{1-\beta}\) so với gradient đơn lẻ. Với \(\beta=0.9\), hệ số này bằng \(10\). Đây là hệ số của trạng thái tích lũy, không có nghĩa mọi bước cập nhật thực tế đều tăng đúng 10 lần.

### 1.4. Quy tắc cập nhật chuẩn

Dùng ký hiệu vận tốc \(v_t\) và learning rate \(\eta\):

$$
v_t = \beta v_{t-1} + \eta g_t
$$

$$
\theta_{t+1} = \theta_t - v_t
$$

---

## 2. Nesterov Accelerated Gradient (NAG, Nesterov, 1983)

### 2.1. Bài toán đặt ra

Với Momentum thông thường, khi tham số tiến gần đáy dốc, vận tốc tích lũy \(v_t\) vẫn có thể lớn. Do quán tính, tham số có thể vượt qua điểm cực tiểu (overshoot), gây dao động quanh đáy.

### 2.2. Mô hình hóa toán học

Thay vì tính gradient tại vị trí hiện tại \(\theta_t\), Nesterov tính gradient tại vị trí nhìn trước mà quán tính dự kiến đưa tham số tới:

$$
\begin{cases}
\theta_{\text{look}} = \theta_t - \beta v_{t-1},\\
g_t^{\text{look}} = \nabla J(\theta_{\text{look}}),\\
v_t = \beta v_{t-1} + \eta g_t^{\text{look}}.
\end{cases}
$$

### 2.3. Chứng minh cơ chế phanh chủ động (Smart Braking)

#### Bước 1: Khai triển Taylor của gradient tại điểm dự đoán

Khai triển quanh điểm hiện tại \(\theta_t\):

$$
\begin{aligned}
g_t^{\text{look}}
&= \nabla J(\theta_t-\beta v_{t-1})\\
&\approx \nabla J(\theta_t)-\beta\nabla^2J(\theta_t)v_{t-1}\\
&= g_t-\beta H_t v_{t-1},
\end{aligned}
$$

với \(H_t=\nabla^2J(\theta_t)\) là ma trận Hessian. Phần diễn giải dưới đây giả định đang ở vùng lồi, nơi \(H_t\) xác định dương.

#### Bước 2: Phân tích vận tốc cập nhật \(v_t\)

Thế khai triển trên vào biểu thức tính \(v_t\):

$$
\begin{aligned}
v_t
&= \beta v_{t-1}+\eta(g_t-\beta H_t v_{t-1})\\
&= (\beta I-\eta\beta H_t)v_{t-1}+\eta g_t\\
&= \beta(I-\eta H_t)v_{t-1}+\eta g_t.
\end{aligned}
$$

**Kết quả và lưu ý:** so với Momentum truyền thống \(v_t=\beta v_{t-1}+\eta g_t\), khai triển Taylor bậc nhất cho thấy thêm thành phần hiệu chỉnh \(-\eta\beta H_t v_{t-1}\). Thành phần này có thể làm giảm vận tốc theo những hướng có độ cong lớn, nhưng không phải lúc nào cũng là lực cản: tác dụng phụ thuộc vào hướng của \(v_{t-1}\), trị riêng của Hessian và learning rate.

Ma trận nhân lên phần vận tốc theo khai triển là

$$
C_t=\beta I-\eta\beta H_t
=\beta(I-\eta H_t).
$$

Vì \(H_t\succ0\), các trị riêng của \(C_t\) là \(\beta(1-\eta\lambda_i)\). Chúng không tự động đều nằm trong khoảng ổn định chỉ vì \(H_t\) xác định dương; điều đó còn phụ thuộc vào \(\eta\), \(\beta\) và phổ của \(H_t\).

Trong bài toán lồi trơn với các giả thiết phù hợp và cách chọn learning rate thích hợp, Nesterov Accelerated Gradient có thể đạt tốc độ hội tụ \(\mathcal{O}(1/t^2)\) cho độ dư hàm mục tiêu, so với \(\mathcal{O}(1/t)\) của Gradient Descent chuẩn trong thiết lập tương ứng. Đây là kết quả lý thuyết cho các thuật toán và giả thiết cụ thể, không phải bảo đảm cho mọi bài toán phi lồi.

### 2.4. Quy tắc cập nhật chuẩn

$$
v_t = \beta v_{t-1}
+\eta\nabla J(\theta_t-\beta v_{t-1})
$$

$$
\theta_{t+1}=\theta_t-v_t
$$

---

## 3. AdaGrad — Adaptive Gradient (Duchi et al., 2011)

### 3.1. Bài toán đặt ra

Trong dữ liệu thực tế, chẳng hạn xử lý ngôn ngữ tự nhiên và hệ thống gợi ý, các đặc trưng có thể có tần suất xuất hiện rất khác nhau (sparse features). Một learning rate cố định \(\eta\) cho mọi chiều có thể khiến các chiều có gradient thường xuyên bị cập nhật với bước hiệu dụng ngày càng nhỏ, trong khi các chiều hiếm gặp vẫn cần bước cập nhật đủ lớn khi có tín hiệu.

### 3.2. Mô hình hóa toán học

AdaGrad giữ hướng gradient hiện tại (\(m_t=g_t\)) nhưng thay đổi ma trận tiền điều kiện \(D_t\) dựa trên tổng bình phương gradient lịch sử của từng tọa độ:

$$
\begin{cases}
m_t=g_t,\\
G_t=G_{t-1}+g_t\odot g_t
=\displaystyle\sum_{\tau=1}^{t}g_\tau^{\odot 2},\\
D_t=\operatorname{diag}(\sqrt{G_t}+\epsilon).
\end{cases}
$$

Ký hiệu \(\odot\) là tích Hadamard (nhân từng phần tử); \(\epsilon>0\) là hằng số nhỏ nhằm tránh chia cho \(0\).

### 3.3. Phân tích toán học

Xét quy tắc cập nhật cho tọa độ thứ \(i\), với \(i\in\{1,\ldots,d\}\):

$$
\theta_{t+1,i}
=
\theta_{t,i}
-\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}g_{t,i},
$$

trong đó

$$
G_{t,i}=\sum_{\tau=1}^{t}g_{\tau,i}^2.
$$

**Tính thích ứng theo tọa độ:**

- **Gradient thường xuyên có độ lớn đáng kể:** \(G_{t,i}\) tích lũy nhanh, nên learning rate hiệu dụng \(\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}\) giảm.
- **Gradient hiếm hoặc bằng \(0\) trong nhiều bước:** \(G_{t,i}\) tích lũy chậm hơn, nên khi gradient khác \(0\), learning rate hiệu dụng có thể lớn hơn so với tọa độ có lịch sử gradient lớn.

**Hạn chế của AdaGrad:** do \(g_{\tau,i}^2\ge0\), \(G_{t,i}\) không giảm:

$$
G_{t,i}\ge G_{t-1,i}.
$$

Nếu tổng bình phương gradient ở tọa độ \(i\) phân kỳ, tức \(G_{t,i}\to\infty\), thì

$$
\frac{\eta}{\sqrt{G_{t,i}}+\epsilon}\to0.
$$

Điều này có thể khiến learning rate hiệu dụng giảm quá mạnh trong các giai đoạn sau. Tuy nhiên, \(G_{t,i}\) không nhất thiết phân kỳ trong mọi chuỗi gradient; kết luận giới hạn chỉ đúng khi tổng bình phương gradient thực sự tiến tới vô hạn.

### 3.4. Quy tắc cập nhật chuẩn

$$
G_t=G_{t-1}+g_t\odot g_t
$$

$$
\theta_{t+1}
=
\theta_t-\eta\frac{g_t}{\sqrt{G_t}+\epsilon}
$$

Phép chia trong công thức cuối được thực hiện theo từng tọa độ.

---

## 4. RMSprop — Root Mean Square Propagation (Hinton, 2012)

### 4.1. Bài toán đặt ra

RMSprop khắc phục việc tổng bình phương gradient trong AdaGrad tích lũy không giảm bằng cách thay tổng thuần túy bằng trung bình trượt phân rã hàm mũ (Exponential Moving Average — EMA). Nhờ vậy, gradient xa trong quá khứ dần mất ảnh hưởng.

### 4.2. Mô hình hóa toán học

$$
\begin{cases}
m_t=g_t,\\
v_t=\beta v_{t-1}+(1-\beta)g_t\odot g_t,
\quad \beta\in[0,1),\\
D_t=\operatorname{diag}(\sqrt{v_t}+\epsilon).
\end{cases}
$$

Thông thường, \(\beta\) có thể được chọn gần \(0.9\), tùy bài toán và cách triển khai.

### 4.3. Chứng minh tính thích ứng của quy mô bước nhảy

#### Bước 1: Khai triển đệ quy của \(v_t\)

Với \(v_0=0\), khai triển được:

$$
v_t=(1-\beta)\sum_{\tau=1}^{t}\beta^{t-\tau}g_\tau^{\odot 2}.
$$

Trọng số của gradient trong quá khứ xa (\(\tau\ll t\)) giảm theo cấp số nhân \(\beta^{t-\tau}\).

#### Bước 2: Cửa sổ ghi nhớ hiệu dụng (Effective Window)

Tổng trọng số của EMA vô hạn là

$$
\sum_{k=0}^{\infty}(1-\beta)\beta^k
=(1-\beta)\frac{1}{1-\beta}=1.
$$

Độ dài cửa sổ thời gian hiệu dụng thường được ước lượng gần đúng bằng

$$
N_{\text{eff}}\approx\frac{1}{1-\beta}.
$$

Với \(\beta=0.9\), giá trị này xấp xỉ \(10\) bước. Đây là cách diễn giải gần đúng về độ dài ghi nhớ, không phải cửa sổ cắt cụt chính xác chỉ chứa 10 bước.

#### Bước 3: Quy mô gradient ổn định

Nếu bình phương gradient tại một tọa độ ổn định ở mức \(\bar g^2\), thì sau giai đoạn khởi tạo:

$$
v_t\approx
(1-\beta)\bar g^2\sum_{k=0}^{\infty}\beta^k
=\bar g^2.
$$

Do đó,

$$
\sqrt{v_t}\approx|\bar g|.
$$

Nếu gradient hiện tại cũng có độ lớn gần \(|\bar g|\), tỷ lệ chuẩn hóa \(g_t/(\sqrt{v_t}+\epsilon)\) có độ lớn xấp xỉ \(1\) khi \(\epsilon\) nhỏ so với \(|\bar g|\). Vì vậy, bước cập nhật được chuẩn hóa theo quy mô gradient gần đây ở từng tọa độ.

**Lưu ý:** EMA không bảo đảm \(v_t\) bị chặn với mọi chuỗi gradient. Nếu gradient tăng không giới hạn, \(v_t\) cũng có thể tăng không giới hạn.

### 4.4. Quy tắc cập nhật chuẩn

$$
v_t=\beta v_{t-1}+(1-\beta)g_t\odot g_t
$$

$$
\theta_{t+1}
=
\theta_t-\eta\frac{g_t}{\sqrt{v_t}+\epsilon}
$$

Phép chia và căn bậc hai được thực hiện theo từng tọa độ.

---

## 5. Adam — Adaptive Moment Estimation (Kingma & Ba, 2014)

### 5.1. Bài toán đặt ra

Adam kết hợp hai cơ chế:

- Khả năng tích lũy hướng gradient của Momentum (ước lượng moment bậc một).
- Khả năng điều chỉnh bước cập nhật theo từng tọa độ của RMSprop (ước lượng moment bậc hai).

Adam đồng thời hiệu chỉnh độ chệch ở những bước đầu do các trạng thái moment được khởi tạo bằng vector \(0\).

### 5.2. Mô hình hóa toán học

$$
\begin{cases}
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
& \text{(moment bậc một)},\\
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot 2},
& \text{(moment bậc hai)}.
\end{cases}
$$

Các giá trị siêu tham số mặc định thường dùng trong Adam là

$$
\beta_1=0.9,\qquad \beta_2=0.999.
$$

### 5.3. Chứng minh nhu cầu hiệu chỉnh độ chệch (Bias Correction)

**Vấn đề:** khởi tạo \(m_0=0\) và \(v_0=0\).

#### Bước 1: Khai triển \(m_t\)

Khai triển hồi quy cho ta

$$
m_t=(1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i.
$$

#### Bước 2: Tính kỳ vọng của \(m_t\)

Giả sử gradient qua các bước có cùng kỳ vọng, tức \(\mathbb{E}[g_i]=\mu_g\). Khi đó,

$$
\begin{aligned}
\mathbb{E}[m_t]
&=\mathbb{E}\left[(1-\beta_1)
\sum_{i=1}^{t}\beta_1^{t-i}g_i\right]\\
&=(1-\beta_1)\left(\sum_{i=1}^{t}\beta_1^{t-i}\right)\mu_g.
\end{aligned}
$$

Tổng cấp số nhân là

$$
\sum_{i=1}^{t}\beta_1^{t-i}
=\sum_{k=0}^{t-1}\beta_1^k
=\frac{1-\beta_1^t}{1-\beta_1}.
$$

Thế vào biểu thức kỳ vọng:

$$
\mathbb{E}[m_t]
=(1-\beta_1^t)\mu_g.
$$

Tương tự, dưới giả thiết kỳ vọng của bình phương gradient ổn định,

$$
\mathbb{E}[v_t]
=(1-\beta_2^t)\mathbb{E}[g_t^{\odot 2}].
$$

#### Bước 3: Hiệu chỉnh độ chệch

Vì \(\beta_1,\beta_2\in(0,1)\), ở những bước đầu, các hệ số \(1-\beta_1^t\) và \(1-\beta_2^t\) nhỏ hơn \(1\). Chẳng hạn, với \(t=1\) và \(\beta_1=0.9\), ta có \(1-\beta_1^t=0.1\). Do đó, moment chưa hiệu chỉnh bị kéo về phía \(0\) trong giai đoạn đầu.

Ta dùng các ước lượng đã hiệu chỉnh:

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}.
$$

Với các giả thiết về kỳ vọng nêu trên, phép chia này loại bỏ hệ số suy giảm do khởi tạo zero. Khi \(t\to\infty\), \(\beta_1^t\to0\) và \(\beta_2^t\to0\), nên các hệ số hiệu chỉnh tiến tới \(1\):

$$
1-\beta_1^t\to1,
\qquad
1-\beta_2^t\to1.
$$

### 5.4. Quy tắc cập nhật chuẩn

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t\odot g_t
$$

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

$$
\theta_{t+1}
=
\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Các phép toán căn bậc hai và chia được thực hiện theo từng tọa độ.

---

## 6. AdamW — Decoupled Weight Decay (Loshchilov & Hutter, 2017)

### 6.1. Bài toán đặt ra

Trong Adam truyền thống, đưa số hạng phạt \(L_2\) vào hàm mục tiêu làm cho gradient của số hạng phạt đi qua các phép tính moment và bước chuẩn hóa thích ứng. Vì thế, \(L_2\) regularization và weight decay không còn tương đương theo cùng cách như trong SGD với learning rate cố định.

### 6.2. Chứng minh sự khác biệt giữa \(L_2\) regularization và adaptive scaling trong Adam

Xét hàm mục tiêu có số hạng phạt \(L_2\):

$$
\mathcal{J}_{\text{reg}}(\theta)
=
J(\theta)+\frac{\lambda}{2}\|\theta\|_2^2.
$$

#### Bước 1: Tính gradient tổng

$$
\nabla\mathcal{J}_{\text{reg}}(\theta_t)
=
\nabla J(\theta_t)+\lambda\theta_t
=
g_t+\lambda\theta_t.
$$

#### Bước 2: Đưa gradient tổng vào Adam truyền thống

Adam sử dụng toàn bộ \(g_t+\lambda\theta_t\) để cập nhật cả moment bậc một lẫn moment bậc hai:

$$
m_t=\beta_1m_{t-1}
+(1-\beta_1)(g_t+\lambda\theta_t)
$$

$$
v_t=\beta_2v_{t-1}
+(1-\beta_2)(g_t+\lambda\theta_t)^{\odot 2}.
$$

#### Bước 3: Phân tích quy tắc cập nhật

Để minh họa cơ chế, tạm bỏ qua hiệu chỉnh độ chệch và xem các moment đã ổn định. Khi đó, dạng cập nhật có thể được viết gần đúng là

$$
\theta_{t+1}
\approx
\theta_t-
\frac{\eta}{\sqrt{v_t}+\epsilon}
\odot(g_t+\lambda\theta_t).
$$

Tách hai thành phần:

$$
\begin{aligned}
\theta_{t+1}
\approx{}&
\theta_t-
\underbrace{\frac{\eta}{\sqrt{v_t}+\epsilon}\odot g_t}_{\text{Cập nhật theo hàm mục tiêu}}\\
&-
\underbrace{\frac{\eta\lambda}{\sqrt{v_t}+\epsilon}\odot\theta_t}_{\text{Thành phần do }L_2}.
\end{aligned}
$$

Vì thế, hệ số co rút hiệu dụng của tọa độ \(i\), xét theo biểu thức xấp xỉ này, phụ thuộc vào \(v_{t,i}\):

$$
\lambda_{\text{eff},i}
=
\frac{\eta\lambda}{\sqrt{v_{t,i}}+\epsilon}.
$$

- Nếu \(v_{t,i}\) lớn, thành phần co rút theo tọa độ đó nhỏ hơn.
- Nếu \(v_{t,i}\) nhỏ, thành phần co rút có thể lớn hơn.

Như vậy, với optimizer thích ứng, số hạng \(L_2\) bị ảnh hưởng bởi cơ chế chuẩn hóa gradient, thay vì tạo ra một phép suy giảm trọng số tách biệt và đồng nhất trên các tọa độ.

### 6.3. Giải pháp của AdamW: Tách rời (Decouple) Weight Decay

AdamW không đưa \(\lambda\theta_t\) vào các phép tính moment \(m_t\) và \(v_t\). Các moment được tính từ gradient của hàm mục tiêu gốc \(g_t=\nabla J(\theta_t)\); weight decay được áp dụng riêng trong bước cập nhật tham số:

$$
\theta_{t+1}
=
\theta_t-\eta\lambda\theta_t
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

Viết gọn:

$$
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

**Kết quả:** hệ số suy giảm trọng số trực tiếp là \(1-\eta\lambda\), áp dụng đồng nhất trên các tọa độ trước khi cộng với bước cập nhật thích ứng. Thành phần weight decay vì vậy không bị chia cho \(\sqrt{\hat v_t}+\epsilon\).

---

## 7. Bảng tổng hợp so sánh cấu trúc toán học

| Thuật toán | Vector hướng \(m_t\) | Ma trận tỉ lệ \(D_t\) | Cơ chế triệt tiêu / thích ứng |
|---|---|---|---|
| SGD | \(g_t\) | \(I\) | Không có moment tích lũy hoặc tiền điều kiện thích ứng. |
| Momentum | \(\beta m_{t-1}+g_t\) | \(I\) | Tích lũy gradient quá khứ theo trọng số giảm hàm mũ; gradient ổn định có thể được tích lũy với hệ số tiến tới \(\frac{1}{1-\beta}\). |
| NAG | \(\beta v_{t-1}+\eta\nabla J(\theta_t-\beta v_{t-1})\) trong quy ước vận tốc có learning rate | \(I\) | Tính gradient tại điểm nhìn trước; hiệu chỉnh phụ thuộc vào độ cong địa phương. |
| AdaGrad | \(g_t\) | \(\operatorname{diag}\left(\sqrt{\sum_{\tau=1}^{t}g_\tau^{\odot2}}+\epsilon\right)\) | Điều chỉnh bước theo tổng bình phương gradient tích lũy; mẫu số không giảm. |
| RMSprop | \(g_t\) | \(\operatorname{diag}\left(\sqrt{\operatorname{EMA}(g_t^{\odot2})}+\epsilon\right)\) | Dùng EMA để giảm ảnh hưởng của gradient xa trong quá khứ. |
| Adam | \(\hat m_t=\frac{\operatorname{EMA}(g_t)}{1-\beta_1^t}\) | \(\operatorname{diag}\left(\sqrt{\frac{\operatorname{EMA}(g_t^{\odot2})}{1-\beta_2^t}}+\epsilon\right)\) | Kết hợp moment bậc một, moment bậc hai và hiệu chỉnh độ chệch. |
| AdamW | \(\hat m_t=\frac{\operatorname{EMA}(g_t)}{1-\beta_1^t}\) | \(\operatorname{diag}\left(\sqrt{\frac{\operatorname{EMA}(g_t^{\odot2})}{1-\beta_2^t}}+\epsilon\right)\) | Giống Adam về moment, nhưng tách weight decay khỏi phép chuẩn hóa thích ứng. |

**Quy ước:** trong các công thức ma trận tiền điều kiện, căn bậc hai, cộng \(\epsilon\), phép chia và tích Hadamard được áp dụng theo từng tọa độ. Các biến vận tốc trong Momentum/NAG có quy ước đặt learning rate hơi khác với vector moment \(m_t\) trong Adam; cần giữ nhất quán quy ước khi so sánh công thức.
