# 1. Định nghĩa Ma trận & Kích thước (Shapes & Dimensions)

## Bảng quy ước ký hiệu và kích thước

| Ký hiệu | Ý nghĩa toán học | Kích thước (Shape) | Không gian vector |
|---|---|---|---|
| $$N$$ | Số lượng mẫu quan sát trong tập dữ liệu | Vô hướng | $$\mathbb{N}^*$$ |
| $$d$$ | Số lượng đặc trưng (Features) | Vô hướng | $$\mathbb{N}^*$$ |
| $$C$$ | Số lượng lớp phân loại rời rạc (Classes) | Vô hướng | $$\mathbb{N}_{\geq 2}^*$$ |
| $$X$$ | Ma trận dữ liệu quan sát (Design Matrix) | $$(N \times d)$$ | $$\mathbb{R}^{N \times d}$$ hoặc $$\mathbb{N}^{N \times d}$$ hoặc $$\{0,1\}^{N \times d}$$ |
| $$x_i^T$$ | Vector hàng biểu diễn mẫu thứ $$i$$ | $$(1 \times d)$$ | Không gian đặc trưng |
| $$Y$$ | Vector nhãn lớp thực tế | $$(N \times 1)$$ | $$\{1,2,\dots,C\}^N$$ |
| $$T$$ | Ma trận nhãn mã hóa One-Hot (Ground Truth Indicator) | $$(N \times C)$$ | $$\{0,1\}^{N \times C}$$ |
| $$\boldsymbol{\pi}$$ | Vector xác suất tiên nghiệm của các lớp (Priors) | $$(C \times 1)$$ | $$\Delta^{C-1} \subset [0,1]^{C \times 1}$$ |
| $$M$$ | Ma trận kỳ vọng theo lớp (Gaussian NB) | $$(C \times d)$$ | $$\mathbb{R}^{C \times d}$$ |
| $$\Sigma$$ | Ma trận phương sai theo lớp (Gaussian NB) | $$(C \times d)$$ | $$\mathbb{R}_{>0}^{C \times d}$$ |
| $$\Theta$$ | Ma trận tham số phân phối đa thức (Multinomial NB) | $$(C \times d)$$ | $$[0,1]^{C \times d}$$ |
| $$P$$ | Ma trận tham số phân phối Bernoulli (Bernoulli NB) | $$(C \times d)$$ | $$[0,1]^{C \times d}$$ |
| $$G$$ | Ma trận điểm số phân biệt logarit (Log-Posterior Scores) | $$(N \times C)$$ | $$\mathbb{R}^{N \times C}$$ |
| $$\hat{Y}$$ | Vector nhãn dự đoán cực đại hậu nghiệm (MAP labels) | $$(N \times 1)$$ | $$\{1,2,\dots,C\}^N$$ |

## Cấu trúc hiển thị tường minh ma trận và vector

Ma trận dữ liệu $$X$$ và ma trận chỉ thị nhãn One-Hot $$T$$ (trong đó $$T_{ic}=\mathbb{I}(y_i=c)$$):

$$X=\begin{bmatrix}x_{11}&x_{12}&\cdots&x_{1d}\\x_{21}&x_{22}&\cdots&x_{2d}\\\vdots&\vdots&\ddots&\vdots\\x_{N1}&x_{N2}&\cdots&x_{Nd}\end{bmatrix}=\begin{bmatrix}x_1^T\\x_2^T\\\vdots\\x_N^T\end{bmatrix}\in\mathbb{R}^{N\times d},\quad T=\begin{bmatrix}t_{11}&\cdots&t_{1C}\\t_{21}&\cdots&t_{2C}\\\vdots&\ddots&\vdots\\t_{N1}&\cdots&t_{NC}\end{bmatrix}\in\{0,1\}^{N\times C}$$

Vector xác suất tiên nghiệm $$\boldsymbol{\pi}$$ thỏa mãn điều kiện thuộc đơn vị hình học (Simplex) $$\sum_{c=1}^C\pi_c=1$$:

$$\boldsymbol{\pi}=\begin{bmatrix}\pi_1\\\pi_2\\\vdots\\\pi_C\end{bmatrix}\in[0,1]^{C\times 1}$$

Các ma trận tham số điều kiện $$P(X_j\mid Y=c)$$ kích thước $$(C\times d)$$:

**Gaussian Naive Bayes (Kỳ vọng $$M$$ và Phương sai $$\Sigma$$):**

$$M=\begin{bmatrix}\mu_{11}&\cdots&\mu_{1d}\\\vdots&\ddots&\vdots\\\mu_{C1}&\cdots&\mu_{Cd}\end{bmatrix}=\begin{bmatrix}\boldsymbol{\mu}_1^T\\\vdots\\\boldsymbol{\mu}_C^T\end{bmatrix},\quad\Sigma=\begin{bmatrix}\sigma_{11}^2&\cdots&\sigma_{1d}^2\\\vdots&\ddots&\vdots\\\sigma_{C1}^2&\cdots&\sigma_{Cd}^2\end{bmatrix}=\begin{bmatrix}\boldsymbol{\sigma}_1^{2T}\\\vdots\\\boldsymbol{\sigma}_C^{2T}\end{bmatrix}$$

**Multinomial Naive Bayes** ($$\Theta$$ thỏa mãn ràng buộc tổng hàng bằng $$1$$):

$$\Theta=\begin{bmatrix}\theta_{11}&\cdots&\theta_{1d}\\\vdots&\ddots&\vdots\\\theta_{C1}&\cdots&\theta_{Cd}\end{bmatrix}\in[0,1]^{C\times d},\quad\text{với }\sum_{j=1}^d\theta_{cj}=1,\ \forall c\in\{1,\dots,C\}$$

**Bernoulli Naive Bayes** ($$P$$ chứa các tham số nhị phân):

$$P=\begin{bmatrix}p_{11}&\cdots&p_{1d}\\\vdots&\ddots&\vdots\\p_{C1}&\cdots&p_{Cd}\end{bmatrix}\in[0,1]^{C\times d},\quad p_{cj}=P(X_j=1\mid Y=c)$$

# 2. Quy trình tính toán (Forward Pass)

## Định lý Bayes và Giả thiết Độc lập có điều kiện (Conditional Independence)

Theo Định lý Bayes, xác suất hậu nghiệm (Posterior Probability) của lớp $$c$$ khi quan sát vector đặc trưng $$x\in\mathbb{R}^d$$:

$$P(Y=c\mid x)=\frac{P(Y=c)P(x\mid Y=c)}{P(x)}=\frac{P(Y=c)P(x_1,x_2,\dots,x_d\mid Y=c)}{\sum_{k=1}^C P(Y=k)P(x_1,x_2,\dots,x_d\mid Y=k)}$$

**Giả thiết Naive Bayes:** Toàn bộ $$d$$ đặc trưng thành phần độc lập có điều kiện với nhau khi biết nhãn lớp $$Y=c$$:

$$P(x\mid Y=c)=\prod_{j=1}^d P(x_j\mid Y=c)$$

Thay vào công thức Bayes:

$$P(Y=c\mid x)=\frac{\pi_c\prod_{j=1}^dP(x_j\mid Y=c)}{\sum_{k=1}^C\pi_k\prod_{j=1}^dP(x_j\mid Y=k)}$$

## Quy tắc quyết định Bayes Cực đại Hậu nghiệm (MAP Decision Rule)

Do mẫu số $$P(x)$$ bất biến đối với mọi lớp $$c$$, bài toán phân loại tương đương với việc tìm đối số cực đại hóa tử số:

$$\hat{y}=\arg\max_{c\in\{1,\dots,C\}}P(Y=c\mid x)=\arg\max_{c\in\{1,\dots,C\}}\left[\pi_c\prod_{j=1}^dP(x_j\mid Y=c)\right]$$

Để tránh hiện tượng tràn số dưới (Numerical Underflow) khi tích của nhiều xác suất nhỏ tiến về $$0$$, chuyển đổi bài toán sang miền Logarit thông qua hàm phân biệt logarit $$g_c(x)$$:

$$g_c(x)=\ln\pi_c+\sum_{j=1}^d\ln P(x_j\mid Y=c)$$

$$\hat{y}=\arg\max_{c\in\{1,\dots,C\}}g_c(x)$$

## Khai triển hàm phân biệt $$g_c(x)$$ cho từng biến thể

### Gaussian Naive Bayes (Biến liên tục $$x_j\in\mathbb{R}$$)

$$P(x_j\mid Y=c)=\frac{1}{\sqrt{2\pi\sigma_{cj}^2}}\exp\left(-\frac{(x_j-\mu_{cj})^2}{2\sigma_{cj}^2}\right)$$

$$g_c(x)=\ln\pi_c-\frac{1}{2}\sum_{j=1}^d\ln(2\pi\sigma_{cj}^2)-\frac{1}{2}\sum_{j=1}^d\frac{(x_j-\mu_{cj})^2}{\sigma_{cj}^2}$$

### Multinomial Naive Bayes (Biến đếm tần suất $$x_j\in\mathbb{N}$$)

$$P(x\mid Y=c)=\frac{(\sum_{j=1}^d x_j)!}{\prod_{j=1}^d x_j!}\prod_{j=1}^d\theta_{cj}^{x_j}$$

Bỏ qua số hạng giai thừa không phụ thuộc vào lớp $$c$$:

$$g_c(x)=\ln\pi_c+\sum_{j=1}^d x_j\ln\theta_{cj}=\ln\pi_c+x^T\ln\boldsymbol{\theta}_c$$

### Bernoulli Naive Bayes (Biến nhị phân chỉ thị $$x_j\in\{0,1\}$$)

$$P(x_j\mid Y=c)=p_{cj}^{x_j}(1-p_{cj})^{1-x_j}$$

$$g_c(x)=\ln\pi_c+\sum_{j=1}^d\left[x_j\ln p_{cj}+(1-x_j)\ln(1-p_{cj})\right]=\ln\pi_c+\sum_{j=1}^d x_j\ln\left(\frac{p_{cj}}{1-p_{cj}}\right)+\sum_{j=1}^d\ln(1-p_{cj})$$

## Chiếu kích thước (Dimension Tracking) trên toàn bộ ma trận dữ liệu

Xét ma trận điểm số $$G\in\mathbb{R}^{N\times C}$$ với phần tử $$G_{ic}=g_c(x_i)$$:

**Multinomial NB:**

$$\underbrace{X}_{(N\times d)}\cdot\underbrace{\Theta^T}_{(d\times C)}+\underbrace{\mathbf{1}_N}_{(N\times 1)}\cdot\underbrace{(\ln\boldsymbol{\pi})^T}_{(1\times C)}\longrightarrow(N\times C)$$

**Bernoulli NB:**

$$W_{\mathrm{Ber}}=\ln P-\ln(\mathbf{1}_{C\times d}-P)\in\mathbb{R}^{C\times d}$$

$$b_{\mathrm{Ber}}=\ln\boldsymbol{\pi}+\left(\ln(\mathbf{1}_{C\times d}-P)\right)\mathbf{1}_d\in\mathbb{R}^{C\times 1}$$

$$\underbrace{X}_{(N\times d)}\cdot\underbrace{W_{\mathrm{Ber}}^T}_{(d\times C)}+\underbrace{\mathbf{1}_N}_{(N\times 1)}\cdot\underbrace{b_{\mathrm{Ber}}^T}_{(1\times C)}\longrightarrow(N\times C)$$

**Gaussian NB:**

Định nghĩa ma trận nghịch đảo phương sai $$V=\Sigma^{\odot-1}\in\mathbb{R}^{C\times d}$$ với $$V_{cj}=\frac{1}{\sigma_{cj}^2}$$.

$$G_{ic}=\ln\pi_c-\frac{1}{2}\sum_{j=1}^d\ln(2\pi\sigma_{cj}^2)-\frac{1}{2}\left[(x_i^{\odot 2})^Tv_c-2x_i^T(v_c\odot\mu_c)+(\mu_c^{\odot 2})^Tv_c\right]$$

Áp dụng phép nhân ma trận trên toàn bộ tập dữ liệu tạo ra ma trận $$G\in\mathbb{R}^{N\times C}$$.

**Nhãn dự đoán cuối cùng:**

$$\hat{Y}=\arg\max_{\mathrm{axis}=2}(G)\longrightarrow(N\times 1)$$

# 3. Nguồn gốc Công thức & Hàm Mục tiêu (Objective / Loss Function Derivation)

## Bản chất Mô hình Tạo sinh (Generative Model)

Khác với các mô hình phân biệt (Discriminative Models) trực tiếp mô hình hóa xác suất điều kiện $$P(Y\mid X)$$, Naive Bayes là một mô hình tạo sinh (Generative Model), mô hình hóa phân phối xác suất đồng thời (Joint Distribution):

$$P(X,Y)=P(Y)P(X\mid Y)$$

Hàm mục tiêu được xây dựng từ nguyên lý Ước lượng Hợp lý Cực đại (Maximum Likelihood Estimation - MLE) trên phân phối đồng thời của tập dữ liệu huấn luyện $$\mathcal{D}=\{(x_i,y_i)\}_{i=1}^N$$.

Hàm hợp lý toàn cục trên $$N$$ quan sát độc lập cùng phân phối (i.i.d.):

$$L(\boldsymbol{\pi},\Phi)=\prod_{i=1}^N P(x_i,y_i)=\prod_{i=1}^N\prod_{c=1}^C\left[P(Y=c)P(x_i\mid Y=c;\Phi_c)\right]^{\mathbb{I}(y_i=c)}$$

Trong đó $$\Phi$$ là tập hợp các tham số phân phối thành phần của các đặc trưng, và $$\mathbb{I}(y_i=c)=t_{ic}$$ là biến chỉ thị One-Hot.

Áp dụng giả thiết độc lập có điều kiện:

$$L(\boldsymbol{\pi},\Phi)=\prod_{i=1}^N\prod_{c=1}^C\left[\pi_c\prod_{j=1}^dP(x_{ij}\mid Y=c;\phi_{cj})\right]^{t_{ic}}$$

Lấy logarit tự nhiên hai vế, thu được hàm Hợp lý Logarit (Log-Likelihood):

$$\ell(\boldsymbol{\pi},\Phi)=\sum_{i=1}^N\sum_{c=1}^C t_{ic}\left[\ln\pi_c+\sum_{j=1}^d\ln P(x_{ij}\mid Y=c;\phi_{cj})\right]$$

Tách hàm mục tiêu thành hai thành phần độc lập tuyến tính về mặt tham số:

$$\ell(\boldsymbol{\pi},\Phi)=\underbrace{\sum_{i=1}^N\sum_{c=1}^C t_{ic}\ln\pi_c}_{\ell_{\mathrm{prior}}(\boldsymbol{\pi})}+\underbrace{\sum_{c=1}^C\sum_{j=1}^d\sum_{i=1}^N t_{ic}\ln P(x_{ij}\mid Y=c;\phi_{cj})}_{\ell_{\mathrm{cond}}(\Phi)}$$

Hàm mất mát Negative Log-Likelihood (NLL) cần cực tiểu hóa:

$$J(\boldsymbol{\pi},\Phi)=-\frac{1}{N}\ell(\boldsymbol{\pi},\Phi)$$

## 1. Dạng tổng đại số

$$J(\boldsymbol{\pi},\Phi)=-\frac{1}{N}\sum_{i=1}^N\sum_{c=1}^C t_{ic}\ln\pi_c-\frac{1}{N}\sum_{i=1}^N\sum_{c=1}^C\sum_{j=1}^d t_{ic}\ln P(x_{ij}\mid\phi_{cj})$$

## 2. Dạng vector hóa ma trận

Định nghĩa ma trận logarit của các hàm mật độ điều kiện $$Q\in\mathbb{R}^{N\times C}$$ với phần tử:

$$Q_{ic}=\sum_{j=1}^d\ln P(x_{ij}\mid\phi_{cj})$$

Khi đó hàm mất mát được biểu diễn thông qua tích vô hướng Frobenius của ma trận hoặc phép lấy vết (Trace):

$$J(\boldsymbol{\pi},\Phi)=-\frac{1}{N}\left[\mathbf{1}_C^TT^T\mathbf{1}_N\odot\ln\boldsymbol{\pi}\right]-\frac{1}{N}\mathrm{tr}(T^TQ)=-\frac{1}{N}\left[(\mathbf{1}_N^TT)\ln\boldsymbol{\pi}+\mathrm{tr}(T^TQ)\right]$$

Kiểm tra kích thước vô hướng:

$$J=-\frac{1}{N}\left(\underbrace{(\mathbf{1}_N^TT)}_{(1\times C)}\underbrace{\ln\boldsymbol{\pi}}_{(C\times 1)}+\mathrm{tr}\left(\underbrace{T^T}_{(C\times N)}\underbrace{Q}_{(N\times C)}\right)\right)\longrightarrow(1\times 1)$$

# 4. Cơ chế Học & Tối ưu hóa (Closed-form Solution via MLE & MAP)

Do hàm hợp lý logarit $$\ell(\boldsymbol{\pi},\Phi)$$ có thể phân tách thành các hàm độc lập theo từng tham số, toàn bộ quá trình tối ưu hóa dẫn đến Nghiệm đóng giải tích chính xác (Exact Closed-form Solution) mà không cần sử dụng các thuật toán lặp số học.

## Ước lượng Tiên nghiệm $$\boldsymbol{\pi}$$ thông qua Nhân tử Lagrange

Bài toán tối ưu hóa có ràng buộc bình đẳng:

$$\max_{\boldsymbol{\pi}}\sum_{c=1}^C N_c\ln\pi_c\quad\text{sao cho}\quad\sum_{c=1}^C\pi_c=1$$

Với $$N_c=\sum_{i=1}^N t_{ic}$$ là số lượng mẫu thuộc lớp $$c$$.

Thiết lập hàm Lagrange:

$$\mathcal{L}(\boldsymbol{\pi},\lambda)=\sum_{c=1}^C N_c\ln\pi_c-\lambda\left(\sum_{c=1}^C\pi_c-1\right)$$

Lấy đạo hàm riêng và triệt tiêu về $$0$$:

$$\frac{\partial\mathcal{L}}{\partial\pi_c}=\frac{N_c}{\pi_c}-\lambda=0\implies\pi_c=\frac{N_c}{\lambda}$$

Thay vào điều kiện ràng buộc:

$$\sum_{c=1}^C\pi_c=\sum_{c=1}^C\frac{N_c}{\lambda}=\frac{N}{\lambda}=1\implies\lambda=N$$

Suy ra nghiệm đóng của xác suất tiên nghiệm:

$$\pi_c^*=\frac{N_c}{N}=\frac{\sum_{i=1}^N t_{ic}}{N}$$

Dạng vector hóa:

$$\boldsymbol{\pi}^*=\frac{1}{N}T^T\mathbf{1}_N\in\mathbb{R}^{C\times 1}$$

Kiểm tra kích thước:

$$\frac{1}{N}\underbrace{T^T}_{(C\times N)}\underbrace{\mathbf{1}_N}_{(N\times 1)}=(C\times 1)\equiv\mathrm{shape}(\boldsymbol{\pi})$$

## Nghiệm đóng cho Gaussian Naive Bayes

Thành phần log-likelihood cho lớp $$c$$, đặc trưng $$j$$:

$$\ell(\mu_{cj},\sigma_{cj}^2)=-\frac{1}{2}\sum_{i=1}^N t_{ic}\left[\ln(2\pi)+\ln(\sigma_{cj}^2)+\frac{(x_{ij}-\mu_{cj})^2}{\sigma_{cj}^2}\right]$$

**Đạo hàm theo Kỳ vọng $$\mu_{cj}$$:**

$$\frac{\partial\ell}{\partial\mu_{cj}}=\sum_{i=1}^N t_{ic}\frac{x_{ij}-\mu_{cj}}{\sigma_{cj}^2}=0\implies\mu_{cj}^*=\frac{\sum_{i=1}^N t_{ic}x_{ij}}{\sum_{i=1}^N t_{ic}}=\frac{1}{N_c}\sum_{i:y_i=c}x_{ij}$$

**Đạo hàm theo Phương sai $$\sigma_{cj}^2$$:**

$$\frac{\partial\ell}{\partial\sigma_{cj}^2}=-\frac{1}{2}\sum_{i=1}^N t_{ic}\left[\frac{1}{\sigma_{cj}^2}-\frac{(x_{ij}-\mu_{cj})^2}{(\sigma_{cj}^2)^2}\right]=0\implies\sigma_{cj}^{*2}=\frac{1}{N_c}\sum_{i:y_i=c}(x_{ij}-\mu_{cj}^*)^2$$

**Dạng biểu diễn ma trận toàn cục:**

Định nghĩa ma trận đường chéo kích thước mẫu $$D_N=\mathrm{diag}(T^T\mathbf{1}_N)\in\mathbb{R}^{C\times C}$$.

$$M^*=D_N^{-1}T^TX\in\mathbb{R}^{C\times d}$$

$$\Sigma^*=D_N^{-1}T^T(X\odot X)-(M^*\odot M^*)\in\mathbb{R}^{C\times d}$$

Kiểm tra kích thước:

$$M^*=\underbrace{D_N^{-1}}_{(C\times C)}\cdot\underbrace{T^T}_{(C\times N)}\cdot\underbrace{X}_{(N\times d)}=(C\times d)\equiv\mathrm{shape}(M)$$

## Nghiệm đóng cho Multinomial Naive Bayes & Làm mịn Laplace

Hàm log-likelihood cần tối ưu cho lớp $$c$$:

$$\ell(\boldsymbol{\theta}_c)=\sum_{j=1}^d\left(\sum_{i=1}^N t_{ic}x_{ij}\right)\ln\theta_{cj}\quad\text{sao cho}\quad\sum_{j=1}^d\theta_{cj}=1$$

Đặt $$N_{cj}=\sum_{i=1}^N t_{ic}x_{ij}$$ (tổng số lần từ/đặc trưng $$j$$ xuất hiện trong lớp $$c$$). Áp dụng nhân tử Lagrange tương tự phần tiên nghiệm, nghiệm cực đại hợp lý MLE:

$$\theta_{cj}^{\mathrm{MLE}}=\frac{N_{cj}}{\sum_{k=1}^d N_{ck}}$$

**Ước lượng Hậu nghiệm Cực đại (MAP) với Tiên nghiệm Dirichlet (Làm mịn Laplace/Lidstone):**

Khi đặc trưng $$j$$ không xuất hiện trong tập huấn luyện của lớp $$c$$ ($$N_{cj}=0$$), $$\theta_{cj}^{\mathrm{MLE}}=0$$, dẫn đến xác suất toàn bộ chuỗi triệt tiêu về $$0$$. Đặt phân phối tiên nghiệm đối xứng Dirichlet $$\mathrm{Dir}(\alpha)$$ trên $$\boldsymbol{\theta}_c$$:

$$P(\boldsymbol{\theta}_c)\propto\prod_{j=1}^d\theta_{cj}^{\alpha-1}$$

Nghiệm MAP tương ứng với việc làm mịn Laplace ($$\alpha=1$$) hoặc Lidstone ($$\alpha\in(0,1)$$):

$$\theta_{cj}^*=\frac{N_{cj}+\alpha}{\sum_{k=1}^d N_{ck}+\alpha d}$$

Dạng ma trận hóa với tham số làm mịn $$\alpha$$:

$$\Theta^*=\left(\mathrm{diag}\left(T^TX\mathbf{1}_d+\alpha d\mathbf{1}_C\right)\right)^{-1}\left(T^TX+\alpha\mathbf{1}_{C\times d}\right)\in\mathbb{R}^{C\times d}$$

Kiểm tra kích thước:

$$\Theta^*=\underbrace{\mathrm{diag}(\dots)^{-1}}_{(C\times C)}\cdot\underbrace{(T^TX+\alpha\mathbf{1})}_{(C\times d)}=(C\times d)\equiv\mathrm{shape}(\Theta)$$

## Nghiệm đóng cho Bernoulli Naive Bayes

Đạo hàm thành phần log-likelihood theo tham số Bernoulli $$p_{cj}$$:

$$\ell(p_{cj})=\sum_{i=1}^N t_{ic}\left[x_{ij}\ln p_{cj}+(1-x_{ij})\ln(1-p_{cj})\right]$$

$$\frac{\partial\ell}{\partial p_{cj}}=\sum_{i=1}^N t_{ic}\left[\frac{x_{ij}}{p_{cj}}-\frac{1-x_{ij}}{1-p_{cj}}\right]=0\implies p_{cj}^*=\frac{\sum_{i=1}^N t_{ic}x_{ij}}{\sum_{i=1}^N t_{ic}}=\frac{N_{cj}}{N_c}$$

Kết hợp làm mịn Beta-Binomial MAP với tham số Laplace $$\alpha$$:

$$p_{cj}^*=\frac{\sum_{i=1}^N t_{ic}x_{ij}+\alpha}{N_c+2\alpha}$$

Dạng ma trận hóa:

$$P^*=(D_N+2\alpha I_C)^{-1}(T^TX+\alpha\mathbf{1}_{C\times d})\in\mathbb{R}^{C\times d}$$

# 5. Bản chất Đại số, Thống kê & Các vấn đề cốt lõi (Deep Insights)

## Phá vỡ Lời nguyền Số chiều (Mitigating the Curse of Dimensionality)

**Bùng nổ tham số trong phân phối tổng quát:** Đối với $$d$$ biến ngẫu nhiên nhị phân $$x_j\in\{0,1\}$$, không gian trạng thái đồng thời có kích thước $$2^d$$. Để ước lượng bảng xác suất đầy đủ $$P(X_1,\dots,X_d\mid Y=c)$$ mà không có giả thiết độc lập, số lượng tham số cần ước lượng cho mỗi lớp là:

$$\mathcal{O}(2^d-1)$$

Kích thước này tăng theo hàm mũ, đòi hỏi số lượng mẫu $$N$$ khổng lồ để tránh suy biến ma trận hiệp phương sai.

**Giảm bậc tham số của Naive Bayes:** Bằng giả thiết độc lập có điều kiện, phân phối đồng thời phân rã thành tích của $$d$$ phân phối biên duyên:

$$P(X\mid Y=c)=\prod_{j=1}^dP(X_j\mid Y=c)$$

Số lượng tham số cần ước lượng cho mỗi lớp giảm từ hàm mũ xuống hàm tuyến tính bậc nhất:

$$\mathcal{O}(d)$$

Điều này cho phép thuật toán huấn luyện ổn định ngay cả trong bối cảnh số chiều vượt xa số mẫu ($$d\gg N$$, ví dụ: phân loại văn bản, tin sinh học).

## Cấu trúc Hình học của Ranh giới Quyết định (Decision Boundaries)

Xét bài toán phân loại nhị phân ($$C=2$$) giữa lớp $$c=1$$ và $$c=2$$. Ranh giới quyết định được thiết lập tại tập mức mà hàm log-odds bằng $$0$$:

$$\ln\left(\frac{P(Y=1\mid x)}{P(Y=2\mid x)}\right)=0\iff g_1(x)-g_2(x)=0$$

**Gaussian Naive Bayes với Phương sai Khác nhau (Heteroscedastic, $$\sigma_{1j}^2\neq\sigma_{2j}^2$$):**

$$g_1(x)-g_2(x)=\sum_{j=1}^d\left(\frac{1}{2\sigma_{2j}^2}-\frac{1}{2\sigma_{1j}^2}\right)x_j^2+\sum_{j=1}^d\left(\frac{\mu_{1j}}{\sigma_{1j}^2}-\frac{\mu_{2j}}{\sigma_{2j}^2}\right)x_j+K=0$$

**Hình học:** Đây là một phương trình bậc hai đối với $$x$$. Siêu mặt quyết định là một mặt bậc hai (Quadric Surface, tương tự QDA - Quadratic Discriminant Analysis với ma trận hiệp phương sai đường chéo). Các trục đối xứng của mặt bậc hai luôn song song với các trục tọa độ do không có số hạng tích chéo $$x_jx_k$$ ($$j\neq k$$).

**Gaussian Naive Bayes với Phương sai Đồng nhất (Homoscedastic, $$\sigma_{1j}^2=\sigma_{2j}^2=\sigma_j^2$$):**

Hệ số của các số hạng bậc hai $$x_j^2$$ triệt tiêu hoàn toàn:

$$g_1(x)-g_2(x)=\sum_{j=1}^d\left(\frac{\mu_{1j}-\mu_{2j}}{\sigma_j^2}\right)x_j+K'=0\iff w^Tx+b=0$$

**Hình học:** Ranh giới suy biến thành một siêu phẳng tuyến tính $$(d-1)$$ chiều trong $$\mathbb{R}^d$$ (tương đương Linear Discriminant Analysis - LDA với ma trận hiệp phương sai đường chéo).

**Multinomial và Bernoulli Naive Bayes:**

Như đã chứng minh ở Phần 2, hàm log-odds có dạng $$w^Tx+b=0$$, nghĩa là ranh giới phân chia của Multinomial và Bernoulli Naive Bayes luôn luôn là siêu phẳng tuyến tính.

## Cặp Đôi Tạo sinh - Phân biệt (Generative-Discriminative Pair: Naive Bayes vs. Logistic Regression)

Theo phân tích nền tảng của Ng & Jordan (2001), Gaussian/Bernoulli Naive Bayes và Logistic Regression tạo thành một cặp mô hình đối ngẫu:

Cả hai mô hình đều dẫn đến dạng hàm xác suất hậu nghiệm tuyến tính (Logistic Sigmoid function):

$$P(Y=1\mid x)=\sigma(w^Tx+b)$$

**Tốc độ hội tụ thống kê:**

**Naive Bayes (Tạo sinh):** Tối ưu hóa hàm hợp lý đồng thời $$P(X,Y)$$. Mô hình đạt được giới hạn sai số tiệm cận (Asymptotic Error) với tốc độ số lượng mẫu quan sát:

$$N=\mathcal{O}(\ln d)$$

Do đó, Naive Bayes hội tụ tới nghiệm ổn định rất nhanh khi kích thước dữ liệu nhỏ.

**Logistic Regression (Phân biệt):** Tối ưu hóa trực tiếp hàm hợp lý điều kiện $$P(Y\mid X)$$ mà không cần giả thiết độc lập giữa các đặc trưng. Mô hình đòi hỏi số lượng mẫu lớn hơn để hội tụ:

$$N=\mathcal{O}(d)$$

Tuy nhiên, sai số tiệm cận cực tiểu của Logistic Regression luôn nhỏ hơn hoặc bằng Naive Bayes ($$\epsilon_{\mathrm{asympt}}^{\mathrm{LR}}\leq\epsilon_{\mathrm{asympt}}^{\mathrm{NB}}$$) vì nó không bị suy giảm hiệu năng khi giả thiết độc lập có điều kiện bị vi phạm trong thực tế.

## Nghịch lý Ước lượng Xác suất vs. Độ chính xác Phân loại

Mặc dù giả thiết độc lập có điều kiện hầu như luôn bị vi phạm trong dữ liệu thực tế (các đặc trưng thường có tương quan đại số nhất định), Naive Bayes vẫn duy trì độ chính xác phân loại (Classification Accuracy) cao một cách đáng ngạc nhiên:

**Độ chính xác xác suất (Calibration Error):** Giả thiết độc lập khiến tích các xác suất thành phần bị phóng đại, đẩy các giá trị xác suất hậu nghiệm $$P(Y=c\mid x)$$ tiến cực nhanh về $$0$$ hoặc $$1$$. Do đó, ước lượng xác suất của Naive Bayes bị chệch nghiêm trọng (Poorly Calibrated).

**Tính bất biến của toán tử Argmax:** Lớp dự đoán $$\hat{y}=\arg\max_c P(Y=c\mid x)$$ chỉ phụ thuộc vào thứ tự tương đối giữa các hàm phân biệt $$g_c(x)$$, hoàn toàn không phụ thuộc vào giá trị xác suất tuyệt đối. Chừng nào sai số tương quan không làm đảo lộn thứ tự xếp hạng của lớp có xác suất cao nhất, ranh giới quyết định thực tế vẫn bảo toàn tính chính xác phân loại tuyệt đối.