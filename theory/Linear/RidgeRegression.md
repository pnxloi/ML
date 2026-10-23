# Ridge Regression (Hồi quy Ridge)

Hồi quy Ridge (Ridge Regression) — hay còn gọi là Hồi quy tuyến tính với Chính quy hóa \(L_2\) (\(L_2\) Regularization / Tikhonov Regularization) — là phương pháp giải quyết trực tiếp hiện tượng Overfitting (Phương sai cao - High Variance) và Đa cộng tuyến (Multicollinearity) bằng cách cộng thêm một thành phần phạt tỷ lệ thuận với tổng bình phương độ lớn của các trọng số vào hàm mục tiêu.

Dưới đây là toàn bộ giải phẫu toán học về ma trận, nguồn gốc công thức hàm mục tiêu, đạo hàm và chứng minh nghiệm đóng.

## 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

Xét tập dữ liệu gồm \(N\) mẫu và \(d\) đặc trưng. Một nguyên tắc cốt lõi của Regularization là chỉ phạt ma trận trọng số \(W\), tuyệt đối không phạt hệ số chệch \(b\) (bias/intercept) — vì \(b\) chỉ làm nhiệm vụ tịnh tiến siêu phẳng lên xuống theo giá trị trung bình của nhãn \(Y\), không làm thay đổi độ dốc hay độ phức tạp uốn lượn của mô hình.

Do đó, ta phải phân biệt rõ kích thước ma trận trong 2 cách biểu diễn: Tách riêng \(b\) (dùng trong Gradient Descent) và Gộp chung \(b\) (dùng trong Nghiệm đóng).

### Bảng 1: Khi tách riêng \(W\) và \(b\)

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| \(X\) | Ma trận đặc trưng đầu vào | \(N\times d\) | \(N\) hàng (mẫu), \(d\) cột (đặc trưng). |
| \(Y,\hat{Y}\) | Vector nhãn thực tế & dự đoán | \(N\times1\) | Cột chứa \(N\) giá trị mục tiêu / dự đoán. |
| \(W\) | Vector trọng số (Weights) | \(d\times1\) | \(W=[w_1,w_2,\ldots,w_d]^T\) — các tham số chịu phạt \(L_2\). |
| \(b\) | Hệ số chệch (Bias / Intercept) | \(1\times1\) | Hằng số tự do \(w_0\), không chịu phạt \(L_2\). |
| \(\lambda\) | Hệ số chính quy hóa (Regularization strength) | \(1\times1\) | Số thực không âm (\(\lambda\geq0\)), điều chỉnh mức độ phạt. |

### Bảng 2: Khi gộp chung \(b\) và \(W\) (Để giải Nghiệm đóng - Normal Equation)

| Ký hiệu | Tên gọi | Kích thước (Shape) | Chi tiết biểu diễn bên trong |
|---|---|---|---|
| \(\bar{X}\) | Ma trận đặc trưng mở rộng | \(N\times(d+1)\) | \(\bar{X}=[\mathbf{1}_{N\times1}\mid X]\) (ghép cột toàn số 1 vào đầu \(X\)). |
| \(\bar{W}\) | Vector trọng số mở rộng | \((d+1)\times1\) | \(\bar{W}=[b,W^T]^T=[b,w_1,w_2,\ldots,w_d]^T\). |
| \(I_d\) | Ma trận đơn vị chuẩn | \(d\times d\) | Đường chéo chính toàn số 1, các vị trí khác bằng 0. |
| \(\tilde{I}\) | Ma trận đơn vị khuyết phần tử đầu | \((d+1)\times(d+1)\) | Đường chéo là \([0,1,1,\ldots,1]\) (Số 0 ở dòng 1 cột 1 để bỏ qua không phạt \(b\)). |

Hình thái chi tiết của ma trận \(\tilde{I}\):

$$
\tilde{I}=
\begin{bmatrix}
0 & 0 & 0 & \cdots & 0\\
0 & 1 & 0 & \cdots & 0\\
0 & 0 & 1 & \cdots & 0\\
\vdots & \vdots & \vdots & \ddots & \vdots\\
0 & 0 & 0 & \cdots & 1
\end{bmatrix}_{(d+1)\times(d+1)}
$$

## 2. Quy trình tính toán (Forward Pass)

Bước tính dự đoán \(\hat{Y}\) của Ridge Regression không có bất kỳ sự khác biệt nào so với Linear Regression thông thường. Thành phần \(L_2\) chỉ can thiệp vào hàm mất mát lúc huấn luyện để ép \(W\) nhỏ xuống, không tham gia vào công thức tính \(\hat{Y}\):

**Dạng tách riêng \(b\):**

$$
\hat{Y}=XW+b
$$

Chiếu kích thước:

$$
(N\times d)\cdot(d\times1)+(1\times1)
\xrightarrow{\text{broadcast}}
(N\times1)
$$

**Dạng gộp chung \(b\):**

$$
\hat{Y}=\bar{X}\bar{W}
$$

Chiếu kích thước:

$$
(N\times(d+1))\cdot((d+1)\times1)\rightarrow(N\times1)
$$

## 3. Hàm mục tiêu (Objective Function) & Nguồn gốc Công thức

### 3.1. Biểu thức Hàm mục tiêu (Tách riêng \(W\) và \(b\))

Hàm mục tiêu của Ridge Regression là tổng của Hàm mất mát sai số bình phương (MSE Loss) và Thành phần phạt chuẩn \(L_2\) bình phương (Squared \(L_2\)-norm) của vector trọng số \(W\):

$$
\underbrace{
\frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
}_{\text{MSE Loss}}
\+
\underbrace{
\frac{\lambda}{2N}\sum_{j=1}^{d}w_j^2
}_{L_2\text{ Regularization Penalty}}
$$

(Lưu ý: Một số tài liệu viết hệ số phạt là \(\frac{\lambda}{2}\) thay vì \(\frac{\lambda}{2N}\) khi dùng với tổng sai số \(\frac{1}{2}\sum(\hat{y}_i-y_i)^2\). Hai cách viết hoàn toàn tương đương nhau, chỉ khác nhau hệ số tỉ lệ hằng số \(N\) gắn vào \(\lambda\)).

**Biểu diễn dưới dạng Ma trận:**

Vì chuẩn \(L_2\) bình phương của vector cột \(W\in\mathbb{R}^{d\times1}\) là:

$$
\|W\|_2^2=\sum_{j=1}^{d}w_j^2=W^TW
$$

Chiếu kích thước của thành phần phạt: \(W^T\) là \((1\times d)\) nhân với \(W\) là \((d\times1)\rightarrow(1\times1)\) (một số vô hướng).

Do đó, hàm mục tiêu dạng ma trận là:

$$
J(W,b)=
\frac{1}{2N}(XW+b-Y)^T(XW+b-Y)
+\frac{\lambda}{2N}W^TW
$$

Nếu viết ở dạng gộp chung \(\bar{W}\in\mathbb{R}^{(d+1)\times1}\), để không phạt phần tử đầu tiên là \(b\), ta kẹp ma trận \(\tilde{I}\) vào giữa \(\bar{W}^T\) và \(\bar{W}\):

$$
\bar{W}^T\tilde{I}\bar{W}
\=
\begin{bmatrix}
b & w_1 & \cdots & w_d
\end{bmatrix}
\begin{bmatrix}
0 & 0 & \cdots & 0\\
0 & 1 & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots\\
0 & 0 & \cdots & 1
\end{bmatrix}
\begin{bmatrix}
b\\
w_1\\
\vdots\\
w_d
\end{bmatrix}
=0\cdot b^2+w_1^2+\cdots+w_d^2=W^TW
$$

Chiếu kích thước:

$$
(1\times(d+1))\cdot((d+1)\times(d+1))\cdot((d+1)\times1)
\rightarrow(1\times1)
$$

Khi đó hàm mục tiêu gộp (thường bỏ mẫu số \(N\) để rút gọn nghiệm đóng) có dạng:

$$
J(\bar{W})=
\frac{1}{2}(\bar{X}\bar{W}-Y)^T(\bar{X}\bar{W}-Y)
+\frac{\lambda}{2}\bar{W}^T\tilde{I}\bar{W}
$$

### 3.2. Nguồn gốc của Công thức \(L_2\) Regularization ở đâu ra?

Thành phần \(\frac{\lambda}{2}W^TW\) không phải được cộng thêm một cách tùy tiện, mà xuất phát chặt chẽ từ 2 nguồn gốc toán học độc lập:

#### Nguồn gốc 1: Bài toán Tối ưu hóa có Ràng buộc (Constrained Optimization & Đối ngẫu Lagrange)

Khi mô hình bị Overfitting (như trong Polynomial Regression bậc cao), các trọng số \(w_j\) thường phình to lên hàng triệu. Để ngăn chặn điều này, nhà toán học đặt ra một điều kiện ràng buộc cứng: Tổng bình phương các trọng số không được vượt quá một bán kính mặt cầu \(C\) cho trước:

$$
\min_{W,b}\frac{1}{2N}\|XW+b-Y\|_2^2
\quad\text{thỏa mãn điều kiện}\quad
\|W\|_2^2\leq C
$$

Theo Phương pháp Nhân tử Lagrange (Karush-Kuhn-Tucker - KKT) trong giải tích lồi, bài toán cực tiểu hóa có ràng buộc bất đẳng thức trên tương đương hoàn toàn với việc cực tiểu hóa hàm Lagrange không ràng buộc sau (với nhân tử Lagrange \(\lambda\geq0\)):

$$
L(W,b,\lambda)=
\frac{1}{2N}\|XW+b-Y\|_2^2
+\frac{\lambda}{2N}(W^TW-C)
$$

Vì \(C\) là hằng số nên khi lấy đạo hàm theo \(W\) và \(b\), cụm \(-\frac{\lambda}{2N}C\) biến mất, để lại chính xác hàm mục tiêu của Ridge Regression! Mỗi giá trị bán kính \(C\) sẽ tương ứng với một hệ số phạt \(\lambda\) (khi \(C\) càng nhỏ \(\Longleftrightarrow\) vùng cho phép của \(W\) càng hẹp \(\Longleftrightarrow\lambda\) càng lớn).

#### Nguồn gốc 2: Ước lượng Hậu nghiệm Cực đại (Maximum A Posteriori - MAP) trong Thống kê Bayes

Trong Linear Regression thuần túy, ta dùng MLE (\(\arg\max_W P(Y\mid X,W)\)) — tức coi \(W\) là hằng số chưa biết và không có bất kỳ niềm tin tiên nghiệm nào về \(W\).

Trong thống kê Bayes (MAP), trước khi nhìn thấy dữ liệu, ta đặt một phân phối tiên nghiệm (Prior Distribution) lên các trọng số \(W\): Ta tin rằng các trọng số \(w_j\) chỉ nên dao động quanh mức \(0\) theo phân phối chuẩn (Gaussian) với kỳ vọng bằng \(0\) và phương sai \(\tau^2\):

$$
w_j\sim\mathcal{N}(0,\tau^2)
$$

$$
P(W)=\prod_{j=1}^{d}\frac{1}{\sqrt{2\pi\tau^2}}
\exp\left(-\frac{w_j^2}{2\tau^2}\right)
=(2\pi\tau^2)^{-d/2}
\exp\left(-\frac{W^TW}{2\tau^2}\right)
$$

Theo định lý Bayes, xác suất hậu nghiệm của \(W\) sau khi quan sát dữ liệu \((X,Y)\) là:

$$
P(W\mid Y,X)\propto
\underbrace{P(Y\mid X,W)}_{\text{Likelihood }\mathcal{N}(XW+b,\sigma^2I)}
\cdot
\underbrace{P(W)}_{\text{Prior }\mathcal{N}(0,\tau^2I)}
$$

Lấy \(-\ln\) hai vế để chuyển bài toán cực đại hóa xác suất hậu nghiệm thành cực tiểu hóa (bỏ qua các hằng số không chứa \(W\)):

$$
-\ln P(W\mid Y,X)=
\frac{1}{2\sigma^2}(XW+b-Y)^T(XW+b-Y)
+\frac{1}{2\tau^2}W^TW+\text{const}
$$

Nhân cả hai vế với \(\sigma^2\) và đặt \(\lambda=\frac{\sigma^2}{\tau^2}\) (tỷ số giữa phương sai nhiễu dữ liệu và phương sai tiên nghiệm của trọng số), ta thu được chính xác hàm mục tiêu của Ridge Regression:

$$
\min_{W,b}
\left[
\frac{1}{2}\|XW+b-Y\|_2^2
+\frac{\lambda}{2}W^TW
\right]
$$

Ý nghĩa sâu sắc từ chứng minh MAP: Hệ số \(\lambda=\frac{\sigma^2}{\tau^2}\) cho thấy: Nếu dữ liệu có nhiễu \(\sigma^2\) rất lớn hoặc ta cực kỳ tin rằng trọng số phải gần \(0\) (\(\tau^2\) rất nhỏ), thì \(\lambda\) phải lớn để kéo mạnh \(W\) về \(0\).

## 4. Cơ chế học (Backward Pass & Nghiệm đóng)

### Cách 1: Học lặp bằng Gradient Descent (Tách riêng \(W\) và \(b\))

Xét hàm mục tiêu có chia trung bình cho \(N\):

$$
J(W,b)=
\frac{1}{2N}(XW+b-Y)^T(XW+b-Y)
+\frac{\lambda}{2N}W^TW
$$

**Đạo hàm của thành phần phạt theo \(W\):**

Theo giải tích ma trận, đạo hàm của dạng toàn phương:

$$
\frac{\partial}{\partial W}(W^TW)=2W
$$

Do đó:

$$
\frac{\partial}{\partial W}
\left(\frac{\lambda}{2N}W^TW\right)
=\frac{\lambda}{2N}\cdot2W
=\frac{\lambda}{N}W
$$

Kiểm tra kích thước: \(\frac{\lambda}{N}\) là số thực \((1\times1)\) nhân với \(W\) kích thước \((d\times1)\rightarrow(d\times1)\). Khớp tuyệt đối!

**Tổng hợp đạo hàm theo \(W\) (\(\frac{\partial J}{\partial W}\)):**

Cộng đạo hàm của phần MSE và đạo hàm của phần phạt \(L_2\):

$$
\frac{\partial J}{\partial W}
\=
\underbrace{\frac{1}{N}X^T(\hat{Y}-Y)}_{(d\times1)}
+
\underbrace{\frac{\lambda}{N}W}_{(d\times1)}
\=
\frac{1}{N}[X^T(XW+b-Y)+\lambda W]
$$

Kiểm tra kích thước: \((d\times N)\cdot(N\times1)+(d\times1)\rightarrow(d\times1)\).

**Đạo hàm theo hệ số chệch \(b\) (\(\frac{\partial J}{\partial b}\)):**

Vì thành phần phạt \(\frac{\lambda}{2N}W^TW\) không chứa \(b\), đạo hàm của nó theo \(b\) bằng \(0\). Vậy \(\frac{\partial J}{\partial b}\) giữ nguyên như Linear Regression:

$$
\frac{\partial J}{\partial b}
\=
\frac{1}{N}\mathbf{1}_{1\times N}^T(\hat{Y}-Y)
\=
\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)
\in\mathbb{R}^{1\times1}
$$

**Quy tắc cập nhật & Hiệu ứng Suy giảm Trọng số (Weight Decay):**

Khi cập nhật \(W\) với tốc độ học \(\alpha\):

$$
W\leftarrow W-\alpha\frac{\partial J}{\partial W}
\=
W-\alpha\left(
\frac{1}{N}X^T(\hat{Y}-Y)+\frac{\lambda}{N}W
\right)
$$

Gộp hai số hạng chứa \(W\) ở đầu lại:

$$
W\leftarrow
\underbrace{\left(1-\frac{\alpha\lambda}{N}\right)}_{\text{Hệ số co }<1}W
-\frac{\alpha}{N}X^T(\hat{Y}-Y)
$$

**Bản chất cơ chế học:** Vì \(\alpha,\lambda,N>0\), hệ số \(\left(1-\frac{\alpha\lambda}{N}\right)\) nhỏ hơn \(1\) (ví dụ \(0.99\)). Nghĩa là ở mỗi bước lặp, trước khi cập nhật theo hướng giảm sai số MSE, bản thân vector trọng số \(W\) luôn bị co ngắn lại một tỷ lệ phần trăm nhất định về phía \(0\). Đó là lý do trong Deep Learning, \(L_2\) Regularization được gọi là Weight Decay (Suy giảm trọng số).

### Cách 2: Chứng minh Nghiệm đóng (Normal Equation / Closed-form Solution)

Để giải phương trình đạo hàm bằng \(0\) trong 1 bước duy nhất, ta dùng biểu thức gộp \(\bar{W}\in\mathbb{R}^{(d+1)\times1}\) và \(\bar{X}\in\mathbb{R}^{N\times(d+1)}\):

$$
J(\bar{W})=
\frac{1}{2}(\bar{X}\bar{W}-Y)^T(\bar{X}\bar{W}-Y)
+\frac{\lambda}{2}\bar{W}^T\tilde{I}\bar{W}
$$

(Nếu dữ liệu \(X\) và \(Y\) đã được tâm hóa - tức trừ đi trung bình cột để \(b=0\), ta không cần cột số \(1\) và chỉ việc thay \(\bar{X},\bar{W},\tilde{I}\) bằng \(X,W,I_d\)).

**Chứng minh từng bước:**

**Bước 1: Khai triển hàm mục tiêu**

$$
J(\bar{W})=
\frac{1}{2}
\left(
\bar{W}^T\bar{X}^T\bar{X}\bar{W}
-2\bar{W}^T\bar{X}^TY
+Y^TY
\right)
+\frac{\lambda}{2}\bar{W}^T\tilde{I}\bar{W}
$$

**Bước 2: Lấy đạo hàm theo vector \(\bar{W}\)**

Áp dụng quy tắc đạo hàm giải tích ma trận:

$$
\frac{\partial}{\partial\bar{W}}(\bar{W}^TA\bar{W})=2A\bar{W}
$$

(khi \(A\) là ma trận đối xứng; ở đây cả \(\bar{X}^T\bar{X}\) và \(\tilde{I}\) đều đối xứng):

$$
\frac{\partial J}{\partial\bar{W}}
\=
\bar{X}^T\bar{X}\bar{W}
-\bar{X}^TY
+\lambda\tilde{I}\bar{W}
$$

**Kiểm tra kích thước từng hạng tử:**

- \(\bar{X}^T\bar{X}\bar{W}\):

$$
((d+1)\times N)\cdot(N\times(d+1))\cdot((d+1)\times1)
\rightarrow((d+1)\times1)
$$

- \(\bar{X}^TY\):

$$
((d+1)\times N)\cdot(N\times1)\rightarrow((d+1)\times1)
$$

- \(\lambda\tilde{I}\bar{W}\):

$$
((d+1)\times(d+1))\cdot((d+1)\times1)\rightarrow((d+1)\times1)
$$

**Bước 3: Cho đạo hàm bằng vector không \(\mathbf{0}_{(d+1)\times1}\)**

$$
\bar{X}^T\bar{X}\bar{W}
\+\lambda\tilde{I}\bar{W}
\-\bar{X}^TY
\=\mathbf{0}
$$

Chuyển \(\bar{X}^TY\) sang vế phải và đặt nhân tử chung \(\bar{W}\) bên phải ở vế trái:

$$
\underbrace{
(\bar{X}^T\bar{X}+\lambda\tilde{I})
}_{(d+1)\times(d+1)}
\underbrace{\bar{W}}_{(d+1)\times1}
\=
\underbrace{\bar{X}^TY}_{(d+1)\times1}
$$

**Bước 4: Nhân nghịch đảo hai vế để thu được Nghiệm đóng của Ridge Regression**

$$
\bar{W}_{Ridge}
\=
(\bar{X}^T\bar{X}+\lambda\tilde{I})^{-1}\bar{X}^TY
$$

(Hoặc nếu không dùng hệ số chệch \(b\), công thức viết gọn là:

$$
W_{Ridge}=(X^TX+\lambda I_d)^{-1}X^TY
$$

).

## 5. Tại sao cộng thêm \(\lambda I_d\) lại giải quyết được Suy biến Ma trận & Giảm Variance?

Trong bài Polynomial Regression trước, khi số đặc trưng \(d\) lớn hơn số mẫu \(N\) (\(d>N\)) hoặc các cột của \(X\) bị đa cộng tuyến, ma trận \(X^TX\) bị suy biến (không khả nghịch, định thức bằng 0). Tại sao chỉ cần cộng thêm \(\lambda I_d\) (với \(\lambda>0\)) thì ma trận \((X^TX+\lambda I_d)\) lại luôn luôn khả nghịch 100%?

### Chứng minh bằng Trị riêng (Eigenvalues) và Dạng toàn phương

Với mọi vector khác không \(v\in\mathbb{R}^{d\times1}\) (\(v\neq0\)), xét dạng toàn phương của ma trận \(X^TX\):

$$
v^T(X^TX)v=(Xv)^T(Xv)=\|Xv\|_2^2\geq0
$$

Điều này chứng tỏ \(X^TX\) là một ma trận nửa xác định dương (Positive Semi-Definite - PSD), tức là mọi trị riêng (eigenvalues) \(\gamma_1,\gamma_2,\ldots,\gamma_d\) của \(X^TX\) đều không âm (\(\gamma_j\geq0\)). Ma trận bị suy biến khi có ít nhất một trị riêng \(\gamma_j=0\).

Khi ta cộng thêm \(\lambda I_d\) (với \(\lambda>0\)), xét dạng toàn phương mới:

$$
\begin{aligned}
v^T(X^TX+\lambda I_d)v
&=v^T(X^TX)v+\lambda v^TI_dv\\
&=\underbrace{\|Xv\|_2^2}_{\geq0}
+\underbrace{\lambda\|v\|_2^2}_{>0\text{ với }v\neq0}\\
&>0
\end{aligned}
$$

Biểu thức luôn lớn hơn \(0\) nghiêm ngặt! Ma trận \((X^TX+\lambda I_d)\) trở thành Ma trận Xác định Dương (Strictly Positive Definite - PD).

Nếu gọi \(v_j\) là vector riêng của \(X^TX\) ứng với trị riêng \(\gamma_j\) (tức \(X^TXv_j=\gamma_jv_j\)), thì:

$$
\begin{aligned}
(X^TX+\lambda I_d)v_j
&=X^TXv_j+\lambda v_j\\
&=(\gamma_j+\lambda)v_j
\end{aligned}
$$

Nghĩa là toàn bộ các trị riêng của ma trận mới đã được dịch chuyển lên thành \(\gamma_j+\lambda>0\). Không còn bất kỳ trị riêng nào bằng \(0\), định thức:

$$
\det(X^TX+\lambda I_d)=\prod_{j=1}^{d}(\gamma_j+\lambda)>0
$$

nên ma trận luôn luôn khả nghịch cho dù số chiều \(d\) có lớn gấp hàng triệu lần số mẫu \(N\)! (Chính vì cộng một dải số \(\lambda\) dọc theo đường chéo chính của ma trận \(X^TX\) giống như đắp một "sống núi" lên đường chéo, nên phương pháp này mới có tên là Ridge — nghĩa là sống núi).

### Tác động lên Bias và Variance

Khi nghịch đảo ma trận, các trị riêng của \((X^TX+\lambda I_d)^{-1}\) là \(\frac{1}{\gamma_j+\lambda}\). Nhờ có \(+\lambda\) ở mẫu số, ngay cả khi \(\gamma_j\rightarrow0\), phân số \(\frac{1}{\gamma_j+\lambda}\) vẫn bị chặn trên bởi \(\frac{1}{\lambda}\) chứ không bùng nổ ra \(\infty\). Do đó:

- **Variance giảm mạnh:** Phương sai của trọng số

$$
\operatorname{Cov}(W_{Ridge})
\=
\sigma^2(X^TX+\lambda I)^{-1}X^TX(X^TX+\lambda I)^{-1}
$$

bị ép nhỏ xuống khi \(\lambda\) tăng.

- **Bias tăng nhẹ:** Vì trọng số bị kéo lệch về phía \(0\),

$$
\mathbb{E}[W_{Ridge}]
\=
(X^TX+\lambda I)^{-1}X^TXW_{true}
\neq W_{true}
$$

Ridge Regression chấp nhận hy sinh một lượng nhỏ Bias để đổi lấy sự sụt giảm rất lớn của Variance, giúp tổng sai số Test MSE đạt cực tiểu.