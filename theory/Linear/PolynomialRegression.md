
# Polynomial Regression (Hồi quy đa thức)

Hồi quy đa thức (Polynomial Regression) thực chất là một phương pháp mở rộng không gian đặc trưng để mô hình hóa các mối quan hệ phi tuyến tính (non-linear) giữa đầu vào và đầu ra, nhưng lại giải quyết hoàn toàn bằng bộ máy toán học của Hồi quy tuyến tính (Linear Regression).

Tại sao đường cong bậc cao lại gọi là "tuyến tính"? Vì tính "tuyến tính" trong học máy được xét theo tham số trọng số, không phải theo biến đầu vào. Hàm:

$$
\hat{y} = w_1x + w_2x^2 + w_3x^3 + b
$$

là phi tuyến theo biến đầu vào, nhưng tuyến tính bậc nhất theo các trọng số.

Dưới đây là giải phẫu chi tiết về cách biến đổi ma trận đặc trưng (Polynomial Features), quy trình tính toán, cơ chế học và bản chất toán học của sự đánh đổi Bias – Variance.

---

## 1. Biến đổi Ma trận Đặc trưng Đa thức (Polynomial Features & Shapes)

Để vẽ được đường cong thay vì đường thẳng, ta dùng một hàm ánh xạ đặc trưng (Feature Map) ký hiệu là:

$$
\Phi(X)
$$

nhằm biến ma trận đầu vào có kích thước:

$$
N \times d
$$

thành một ma trận mới có kích thước:

$$
N \times D
$$

với số chiều lớn hơn:

$$
D > d
$$

### Trường hợp 1: Dữ liệu 1 chiều (d = 1) mở rộng lên đa thức bậc p

Giả sử mỗi mẫu chỉ có 1 đặc trưng. Khi mở rộng lên bậc p, mỗi số thực được biến thành một vector hàng gồm p phần tử:

$$
[x_i, x_i^2, x_i^3, \dots, x_i^p]
$$

Ở đây, số đặc trưng mới là:

$$
D = p
$$

Ma trận biến đổi:

$$
\underset{N \times 1}{X}
\=
\begin{bmatrix}
x_1 \\
x_2 \\
\vdots \\
x_N
\end{bmatrix}
\xrightarrow{\text{Ánh xạ } \Phi_p(X)}
\underset{N \times p}{\mathbf{Z}}
\=
\begin{bmatrix}
x_1 & x_1^2 & \dots & x_1^p \\
x_2 & x_2^2 & \dots & x_2^p \\
\vdots & \vdots & \ddots & \vdots \\
x_N & x_N^2 & \dots & x_N^p
\end{bmatrix}
$$

Lưu ý: Nếu gộp chung hệ số chệch b vào trọng số, ta thêm cột:

$$
x^0 = 1
$$

vào đầu ma trận. Khi đó, ma trận này được gọi là Ma trận Vandermonde, có kích thước:

$$
N \times (p+1)
$$

### Trường hợp 2: Dữ liệu nhiều chiều (d > 1) và Đặc trưng tương tác (Interaction Features)

Nếu dữ liệu ban đầu có d đặc trưng, ví dụ d = 2 gồm hai biến đầu vào, và ta mở rộng lên bậc p = 2, Polynomial Features không chỉ lấy bình phương từng biến mà còn lấy tích chéo (interaction term) giữa các biến để nắm bắt sự phụ thuộc lẫn nhau giữa chúng.

Ma trận đầu vào:

$$
\underset{N \times 2}{X}
\=
\begin{bmatrix}
x_{11} & x_{12} \\
x_{21} & x_{22} \\
\vdots & \vdots \\
x_{N1} & x_{N2}
\end{bmatrix}
$$

Ma trận đặc trưng sau khi ánh xạ:

$$
\underset{N \times 5}{\mathbf{Z}}
\=
\begin{bmatrix}
\text{Bậc 1} & & \text{Bậc 2 (Tương tác và Bình phương)} \\
\overbrace{x_{11} \quad x_{12}} & \big\vert{} & \overbrace{x_{11}^2 \quad x_{11}x_{12} \quad x_{12}^2} \\
x_{21} \quad x_{22} & \big\vert{} & x_{21}^2 \quad x_{21}x_{22} \quad x_{22}^2 \\
\vdots \qquad \vdots & \big\vert{} & \vdots \qquad \vdots \qquad \vdots \\
x_{N1} \quad x_{N2} & \big\vert{} & x_{N1}^2 \quad x_{N1}x_{N2} \quad x_{N2}^2
\end{bmatrix}
$$

### Công thức tổng quát tính số cột D của ma trận Z

Khi có d đặc trưng gốc và mở rộng lên đa thức bậc p, tổng số hạng đơn thức:

$$
x_1^{k_1}x_2^{k_2}\dots x_d^{k_d}
$$

thỏa mãn:

$$
1 \leq k_1 + k_2 + \dots + k_d \leq p
$$

được tính bằng công thức tổ hợp lặp (Stars and Bars):

$$
D = \binom{d+p}{p} - 1
$$

$$
D = \frac{(d+p)!}{d!\,p!} - 1
$$

Trừ 1 vì ta tách riêng hằng số bậc 0 là hệ số chệch b. Nếu gộp b vào thành cột số 1, kích thước sẽ là:

$$
\binom{d+p}{p}
$$

**Ví dụ 1:**

$$
d = 2,\quad p = 2
$$

$$
D = \frac{(2+2)!}{2!\,2!} - 1 = 6 - 1 = 5
$$

Có 5 cột, khớp với ma trận Z ở trên.

**Ví dụ 2:**

$$
d = 10,\quad p = 3
$$

$$
D = \frac{13!}{10!\,3!} - 1 = 285
$$

Có 285 cột. Số chiều D tăng nhanh theo tổ hợp khi d và p tăng.

### Bảng tổng hợp kích thước ma trận trong Polynomial Regression

| Ký hiệu | Tên gọi | Kích thước (Shape) | Giải thích |
|---|---|---|---|
| X | Ma trận đặc trưng gốc | N × d | N mẫu, d đặc trưng ban đầu. |
| Z = Φ(X) | Ma trận đặc trưng đa thức (Design Matrix) | N × D | N mẫu, D = C(d + p, p) − 1 đặc trưng sau khi nâng bậc. |
| W | Ma trận trọng số đa thức | D × 1 | Mỗi đặc trưng bậc cao hoặc tương tác có một trọng số riêng. |
| b | Hệ số chệch (Bias / Intercept) | 1 × 1 | Hằng số bậc 0, tương đương w₀. |
| Y, Ŷ | Nhãn thực tế và nhãn dự đoán | N × 1 | Vector cột chứa N giá trị đầu ra. |

---

## 2. Quy trình tính toán (Forward Pass)

Sau khi đã biến đổi X thành Z ở bước tiền xử lý, bài toán trở về chính xác là Linear Regression trên ma trận Z:

$$
\hat{Y} = \mathbf{Z}W + b
$$

### Chiếu kích thước qua từng phép toán

1. **Ánh xạ phi tuyến:** X có kích thước N × d được ánh xạ thành Z có kích thước N × D.

   Bước này cố định, không có tham số học.

2. **Nhân ma trận tuyến tính:**

$$
\mathbf{Z}_{N \times D}W_{D \times 1}
\rightarrow
N \times 1
$$

3. **Cộng Broadcasting với b:**

$$
(N \times 1) + (1 \times 1)
\rightarrow
\hat{Y}_{N \times 1}
$$

Mặc dù Ŷ là một siêu phẳng trong không gian D chiều của Z, khi chiếu ngược về không gian d chiều ban đầu của X, nó uốn lượn thành một đường cong hoặc mặt cong bậc p.

---

## 3. Cơ chế học (Backward Pass, Normal Equation và Vấn đề Số học)

Hàm mất mát vẫn là MSE được suy ra từ Hợp lý cực đại (MLE) với giả định nhiễu Gaussian:

$$
L(W,b)
\=
\frac{1}{2N}
\left\Vert \mathbf{Z}W+b-Y \right\Vert_2^2
$$

Dạng tương đương:

$$
L(W,b)
\=
\frac{1}{2N}
(\hat{Y}-Y)^T(\hat{Y}-Y)
$$

### Cách 1: Học bằng Gradient Descent và bắt buộc chuẩn hóa (Feature Scaling)

Đạo hàm chuỗi theo W và b hoàn toàn tương tự Linear Regression, chỉ thay X bằng Z.

**Sai số trung gian:**

$$
\frac{\partial L}{\partial \hat{Y}}
\=
\frac{1}{N}(\hat{Y}-Y)
$$

Kích thước: N × 1.

**Đạo hàm theo W:**

$$
\frac{\partial L}{\partial W}
\=
\mathbf{Z}^T
\frac{\partial L}{\partial \hat{Y}}
$$

$$
\frac{\partial L}{\partial W}
\=
\frac{1}{N}\mathbf{Z}^T(\hat{Y}-Y)
$$

Kích thước của phép nhân ma trận:

$$
(D \times N)(N \times 1)
\rightarrow
D \times 1
$$

Kết quả khớp với kích thước của W.

**Đạo hàm theo b:**

$$
\frac{\partial L}{\partial b}
\=
\frac{1}{N}
\mathbf{1}_{1 \times N}
(\hat{Y}-Y)
$$

Dạng tổng:

$$
\frac{\partial L}{\partial b}
\=
\frac{1}{N}
\sum_{i=1}^{N}(\hat{y}_i-y_i)
$$

Kích thước: 1 × 1.

### Tại sao Polynomial Regression bằng Gradient Descent bắt buộc phải chuẩn hóa (Standardization)?

Giả sử biến gốc nằm trong khoảng từ 1 đến 100. Khi nâng lên bậc p = 5:

- Cột 1, tương ứng với x¹, có giá trị khoảng 10².
- Cột 5, tương ứng với x⁵, có giá trị vọt lên tới 10¹⁰.

Khi tính đạo hàm:

$$
\frac{\partial L}{\partial W}
\=
\frac{1}{N}\mathbf{Z}^T(\hat{Y}-Y)
$$

đạo hàm theo w₅ có thể lớn hơn đạo hàm theo w₁ hàng trăm triệu lần.

Mặt phẳng hàm Loss lúc này bị kéo dẹt thành một khe hẹp, cực kỳ dốc theo chiều w₅ nhưng lại gần như phẳng theo chiều w₁. Nếu chọn Learning Rate α đủ nhỏ để w₅ không bị nổ (Exploding Gradient), thì w₁ gần như đứng yên, không học được gì.

Do đó, ta cần chuẩn hóa từng cột của Z về kỳ vọng 0 và phương sai 1:

$$
\mathbf{Z}_{norm}
\=
\frac{\mathbf{Z}-\mu}{\sigma}
$$

trước khi chạy Gradient Descent.

### Cách 2: Học bằng nghiệm đóng (Normal Equation) và suy biến ma trận

Nếu gộp cột vector toàn số 1 có kích thước N × 1 vào Z để được ma trận Z mở rộng có kích thước N × (D + 1), nghiệm đóng là:

$$
\bar{W}
\=
(\bar{\mathbf{Z}}^T\bar{\mathbf{Z}})^{-1}
\bar{\mathbf{Z}}^T Y
$$

**Vấn đề đa cộng tuyến (Multicollinearity) và Ill-conditioning**

Khi bậc p cao, các cột x, x², x³, x⁴, ... có thể có độ tương quan tuyến tính rất mạnh với nhau. Ví dụ, trên đoạn [0, 1], đồ thị của x⁴ và x⁵ có hình dạng gần giống nhau.

Điều này làm cho các cột của ma trận Z mở rộng gần như phụ thuộc tuyến tính.

**Hệ quả:** Ma trận vuông:

$$
\bar{\mathbf{Z}}^T\bar{\mathbf{Z}}
$$

có kích thước:

$$
(D+1)\times(D+1)
$$

và có thể có định thức tiến sát về 0:

$$
\det(\bar{\mathbf{Z}}^T\bar{\mathbf{Z}})\approx 0
$$

hay số điều kiện (Condition Number) cực lớn.

Khi nghịch đảo ma trận này, sai số làm tròn rất nhỏ trong máy tính cũng có thể bị khuếch đại mạnh, làm các trọng số W nhảy vọt lên những giá trị âm hoặc dương rất lớn, khiến mô hình mất ổn định và dễ Overfitting.

---

## 4. Nguồn gốc Toán học của Bias và Variance (Bias-Variance Decomposition)

Tại sao bậc đa thức p quá nhỏ, ví dụ p = 1, thì mô hình bị Underfitting (High Bias), còn bậc p quá lớn, ví dụ p = 15, thì mô hình bị Overfitting (High Variance)?

Ta sẽ chứng minh công thức phân rã sai số kỳ vọng để thấy rõ nguồn gốc.

### 4.1. Thiết lập bài toán Toán học

Giả sử quy luật thực sự của tự nhiên sinh ra dữ liệu là một hàm ẩn f(x), và dữ liệu thực tế ta thu thập được luôn bị cộng thêm một nhiễu ngẫu nhiên ε:

$$
y = f(x)+\epsilon
$$

với:

$$
\mathbb{E}[\epsilon]=0
$$

và:

$$
\operatorname{Var}(\epsilon)
\=
\mathbb{E}[\epsilon^2]
\=
\sigma^2
$$

Giả sử ta lấy ngẫu nhiên một tập dữ liệu huấn luyện D gồm N điểm từ tự nhiên để huấn luyện mô hình đa thức bậc p, thu được hàm dự đoán:

$$
\hat{f}_{\mathcal{D}}(x)
$$

Vì tập dữ liệu D là ngẫu nhiên, nếu lấy tập D' khác thì các điểm dữ liệu sẽ hơi khác đi do nhiễu ε, nên bản thân hàm dự đoán cũng là một biến ngẫu nhiên phụ thuộc vào D.

Gọi dự đoán trung bình, nếu ta lặp lại thí nghiệm lấy mẫu D vô số lần và lấy trung bình tất cả các đường cong học được, là:

$$
\bar{f}(x)
\=
\mathbb{E}_{\mathcal{D}}
\left[\hat{f}_{\mathcal{D}}(x)\right]
$$

### 4.2. Chứng minh Công thức Phân rã Bias - Variance (Derivation)

Ta muốn tính sai số bình phương kỳ vọng trên dữ liệu mới (Expected Test MSE) tại một điểm x:

$$
\operatorname{MSE}(x)
\=
\mathbb{E}_{\mathcal{D},\epsilon}
\left[
\left(y-\hat{f}_{\mathcal{D}}(x)\right)^2
\right]
$$

#### Bước 1: Tách nhiễu tự nhiên ε khỏi mô hình

Thay y = f(x) + ε vào và thêm bớt quy luật thực f(x):

$$
\begin{aligned}
\mathbb{E}\left[(y-\hat{f})^2\right]
&=
\mathbb{E}\left[\big((f-\hat{f})+\epsilon\big)^2\right] \\
&=
\mathbb{E}\left[(f-\hat{f})^2\right]
+
2\mathbb{E}\left[\epsilon(f-\hat{f})\right]
+
\mathbb{E}[\epsilon^2]
\end{aligned}
$$

Vì nhiễu ε của điểm dữ liệu mới hoàn toàn độc lập với tập huấn luyện D đã tạo ra hàm dự đoán, và kỳ vọng của ε bằng 0, nên cụm giữa bằng:

$$
2\mathbb{E}[\epsilon]\mathbb{E}[f-\hat{f}]
\=
0
$$

Cụm cuối:

$$
\mathbb{E}[\epsilon^2]=\sigma^2
$$

Vậy ta còn:

$$
\mathbb{E}\left[(y-\hat{f})^2\right]
\=
\mathbb{E}_{\mathcal{D}}\left[(f-\hat{f})^2\right]
+
\sigma^2
$$

#### Bước 2: Tách Bias và Variance bằng cách thêm bớt dự đoán trung bình f̄

Xét riêng cụm:

$$
\mathbb{E}_{\mathcal{D}}\left[(f-\hat{f})^2\right]
$$

ta chèn dự đoán trung bình vào giữa:

$$
\bar{f}=\mathbb{E}[\hat{f}]
$$

Khi đó:

$$
\begin{aligned}
\mathbb{E}\left[(f-\hat{f})^2\right]
&=
\mathbb{E}\left[\big((f-\bar{f})+(\bar{f}-\hat{f})\big)^2\right] \\
&=
\mathbb{E}\left[(f-\bar{f})^2\right]
+
2\mathbb{E}\left[(f-\bar{f})(\bar{f}-\hat{f})\right] \\
&\quad+
\mathbb{E}\left[(\hat{f}-\bar{f})^2\right]
\end{aligned}
$$

Xét cụm tích ở giữa: Vì f (quy luật thật) và f̄ (trung bình kỳ vọng) đều là các hằng số cố định không phụ thuộc vào từng tập D riêng lẻ, ta đưa chúng ra ngoài dấu kỳ vọng:

$$
\begin{aligned}
&2(f-\bar{f})
\cdot
\mathbb{E}_{\mathcal{D}}[\bar{f}-\hat{f}] \\
&=
2(f-\bar{f})
\cdot
\left(\bar{f}-\mathbb{E}_{\mathcal{D}}[\hat{f}]\right) \\
&=
2(f-\bar{f})\cdot(\bar{f}-\bar{f}) \\
&= 0
\end{aligned}
$$

Cụm đầu tiên:

$$
\mathbb{E}[(f-\bar{f})^2]
\=
(f-\bar{f})^2
$$

Gộp tất cả lại, ta thu được phương trình cốt lõi của Học máy:

$$
\begin{aligned}
\underbrace{
\mathbb{E}\left[
\left(y-\hat{f}_{\mathcal{D}}(x)\right)^2
\right]
}_{\text{Tổng Sai Số (Test Error)}}
&=
\underbrace{
\left(
f(x)-\mathbb{E}[\hat{f}_{\mathcal{D}}(x)]
\right)^2
}_{\text{Bias}^2\text{ (Độ chệch bình phương)}} \\
&\quad+
\underbrace{
\mathbb{E}\left[
\left(
\hat{f}_{\mathcal{D}}(x)
\-
\mathbb{E}[\hat{f}_{\mathcal{D}}(x)]
\right)^2
\right]
}_{\text{Variance (Phương sai mô hình)}} \\
&\quad+
\underbrace{\sigma^2}_{\text{Sai số bất khả quy}}
\end{aligned}
$$

### 4.3. Giải thích Ý nghĩa từng Thành phần trong Polynomial Regression

| Thành phần | Công thức | Bản chất Toán học và Hình học | Khi tăng bậc đa thức p |
|---|---|---|---|
| Bias² (Độ chệch bình phương) | (f(x) − f̄(x))² | Sai số do giả định mô hình quá đơn giản. Đo khoảng cách từ mô hình trung bình f̄(x) đến quy luật thật f(x). Nếu quy luật thật là hàm bậc 3 nhưng ta chọn p = 1 (đường thẳng), dù có cho vô hạn dữ liệu thì trung bình các đường thẳng vẫn lệch rất xa đường cong bậc 3, dẫn đến Underfitting. | Giảm mạnh vì đa thức bậc cao đủ linh hoạt để uốn theo nhiều hình dạng của f(x). |
| Variance (Phương sai) | $\mathbb{E}[(\hat{f}_{\mathcal{D}}(x)-\bar{f}(x))^2]$ | Độ nhạy cảm của mô hình với nhiễu trong tập huấn luyện D. Khi bậc p quá cao, đặc biệt khi D gần bằng N, ma trận Z có đủ số chiều để giải hệ phương trình đi qua tất cả N điểm dữ liệu, kể cả nhiễu ε. Chỉ cần thay đổi nhẹ tập D, ma trận nghịch đảo có thể biến động mạnh, làm đường cong thay đổi hình dạng đáng kể, dẫn đến Overfitting. | Tăng mạnh. Trong một số thiết lập hồi quy tuyến tính/đa thức, trung bình phương sai có thể được xấp xỉ theo số chiều đặc trưng: Variance ≈ ((D + 1) / N)σ². Đây là xấp xỉ phụ thuộc giả định, không phải định luật tổng quát cho mọi bài toán. |
| Irreducible Error (Sai số bất khả quy) | σ² = E[ε²] | Nhiễu nội tại của dữ liệu, chẳng hạn sai số đo đạc và yếu tố ngẫu nhiên không có trong đặc trưng X. Không một mô hình nào có thể loại bỏ phần nhiễu này nếu chỉ dựa trên các đặc trưng hiện có. | Không đổi, là hằng số theo giả định của mô hình sinh dữ liệu. |

### Kết luận từ công thức Variance ≈ ((D + 1) / N)σ²

- Khi tăng bậc đa thức p, số cột D của ma trận Z tăng lên, dẫn đến Variance có xu hướng tăng theo số chiều trong một số thiết lập. Nếu p tăng đến khi D + 1 = N và ma trận thiết kế có đủ hạng, mô hình có thể nội suy đi qua mọi điểm huấn luyện. Khi đó, Loss trên tập Train có thể bằng 0, nhưng phương sai và sai số trên tập Test có thể lớn.

- Nếu giữ nguyên bậc p cao nhưng tăng số lượng mẫu dữ liệu N lên rất lớn:

$$
N \rightarrow \infty
$$

thì với D cố định:

$$
\frac{D+1}{N}\rightarrow 0
$$

do đó, thành phần phương sai có thể giảm xuống. Đây là lý do các mô hình phức tạp với nhiều tham số thường cần dữ liệu lớn (Big Data) hoặc sử dụng Regularization (Ridge/Lasso) để hạn chế độ lớn của các trọng số W.
