# Feature Transformation — Biến đổi phân phối

**Mục đích:** Giảm độ lệch (*skewness*), điều chỉnh hình dạng phân phối và hạn chế ảnh hưởng của các giá trị cực trị đối với một số thuật toán. Hiệu quả phụ thuộc vào phân phối dữ liệu và mô hình sử dụng; không phải dữ liệu lệch hoặc có đuôi dày nào cũng cần biến đổi.

## 1. Box-Cox Transformation

**Điều kiện:** Mọi giá trị đầu vào phải dương (\(x>0\)).

**Công thức biến đổi:**

\[
y^{(\lambda)} =
\begin{cases}
\dfrac{x^\lambda-1}{\lambda}, & \lambda\neq 0\\[6pt]
\ln(x), & \lambda=0
\end{cases}
\]

Trong đó:
- \(x\): Giá trị ban đầu.
- \(y^{(\lambda)}\): Giá trị sau biến đổi.
- \(\lambda\): Tham số điều khiển hình dạng phép biến đổi.

**Cơ chế tìm \(\lambda\) tối ưu:**

Ước lượng \(\lambda\) bằng phương pháp cực đại hóa Log-Likelihood dưới giả định phân phối phù hợp. Một dạng hàm mục tiêu thường dùng là:

\[
\begin{aligned}
\ell(\lambda) ={}&
-\frac{n}{2}\ln\left(\hat{\sigma}^2_\lambda\right)\\
&+(\lambda-1)\sum_{i=1}^{n}\ln(x_i)+C
\end{aligned}
\]

Trong đó:
- \(n\): Số quan sát.
- \(\hat{\sigma}^2_\lambda\): Phương sai ước lượng của dữ liệu sau biến đổi.
- \(C\): Hằng số không phụ thuộc vào \(\lambda\).

Giá trị \(\lambda\) tối ưu được chọn để tối đa hóa hàm mục tiêu. Miền tìm kiếm cụ thể phụ thuộc vào cách triển khai; không bắt buộc luôn nằm trong \([-2,2]\).

**Đặc điểm:**
- Có thể giảm độ lệch và làm phân phối gần chuẩn hơn trong những trường hợp phù hợp.
- Không xử lý trực tiếp dữ liệu có giá trị bằng \(0\) hoặc âm.
- Không bảo đảm loại bỏ hoàn toàn độ lệch, đuôi dày hoặc outlier.

## 2. Yeo-Johnson Transformation

**Ưu điểm so với Box-Cox:** Có thể xử lý dữ liệu dương, bằng \(0\) và âm, tức \(x\in\mathbb{R}\).

**Công thức biến đổi:**

\[
y^{(\lambda)} =
\begin{cases}
\dfrac{(x+1)^\lambda-1}{\lambda},
& \lambda\neq 0,\ x\geq 0\\[8pt]
\ln(x+1),
& \lambda=0,\ x\geq 0\\[8pt]
-\dfrac{(1-x)^{2-\lambda}-1}{2-\lambda},
& \lambda\neq 2,\ x<0\\[8pt]
-\ln(1-x),
& \lambda=2,\ x<0
\end{cases}
\]

**Cơ chế tìm \(\lambda\) tối ưu:**

Tương tự Box-Cox, chọn tham số \(\lambda\) bằng cách tối đa hóa Log-Likelihood của phép biến đổi theo giả định thống kê tương ứng.

**Đặc điểm:**
- Không yêu cầu mọi giá trị đầu vào phải dương.
- Có thể giảm độ lệch của phân phối và cải thiện tính phù hợp với một số mô hình.
- Không bảo đảm dữ liệu sau biến đổi tuân theo phân phối chuẩn.
- Vẫn có thể chịu ảnh hưởng của outlier, tùy theo dữ liệu và tham số được chọn.

## 3. Quantile Transform — Biến đổi phân vị

**Khác biệt cốt lõi:** Box-Cox và Yeo-Johnson sử dụng họ phép biến đổi tham số; Quantile Transform ánh xạ dữ liệu dựa trên phân phối tích lũy thực nghiệm và thứ hạng của các giá trị.

**Cơ chế hoạt động:**

1. Ước lượng hàm phân phối tích lũy thực nghiệm (ECDF) từ dữ liệu dùng để fit.
2. Ánh xạ từng giá trị sang xác suất tích lũy tương ứng, thường nằm trong khoảng \([0,1]\).
3. Chọn một trong hai dạng đầu ra:
   - **Uniform:** Giữ giá trị ở dạng phân vị, tương ứng với phân phối đều.
   - **Normal:** Áp dụng hàm nghịch đảo phân phối chuẩn tích lũy \(\Phi^{-1}\) lên xác suất đã ánh xạ để thu được giá trị theo phân phối chuẩn tắc \(\mathcal{N}(0,1)\).

Có thể biểu diễn ý tưởng tổng quát như sau:

\[
z = \Phi^{-1}\big(\widehat{F}(x)\big)
\]

Trong đó \(\widehat{F}(x)\) là xác suất tích lũy được ước lượng từ dữ liệu và \(\Phi^{-1}\) là hàm nghịch đảo CDF của phân phối chuẩn tắc. Trong triển khai thực tế, các giá trị biên thường cần được giới hạn để tránh xác suất bằng đúng \(0\) hoặc \(1\).

**Đặc điểm:**
- Có thể biến đổi nhiều dạng phân phối, kể cả phân phối lệch hoặc đa đỉnh.
- Giảm ảnh hưởng của độ lớn cực trị vì phép ánh xạ chủ yếu dựa trên thứ hạng.
- Có thể làm thay đổi mạnh khoảng cách giữa các giá trị và cấu trúc phân phối ban đầu.
- Không triệt tiêu hoàn toàn ảnh hưởng của outlier; các giá trị cực trị vẫn có thể ảnh hưởng đến thứ hạng và phép ánh xạ.
- Dữ liệu mới nằm ngoài miền quan sát khi fit thường được ánh xạ theo các giá trị biên của phép biến đổi đã học.

## 4. So sánh nhanh

| Tiêu chí | Box-Cox | Yeo-Johnson | Quantile Transform |
|---|---|---|---|
| Điều kiện đầu vào | \(x>0\) | Mọi số thực | Dữ liệu số |
| Cơ chế | Power transform | Power transform | Ánh xạ theo phân vị |
| Tham số chính | \(\lambda\) | \(\lambda\) | Phân phối đầu ra và phân phối tích lũy thực nghiệm |
| Khả năng giảm độ lệch | Có | Có | Có thể |
| Đầu ra gần chuẩn | Không được bảo đảm | Không được bảo đảm | Có thể chọn đầu ra chuẩn |
| Ảnh hưởng của outlier | Vẫn có thể đáng kể | Vẫn có thể đáng kể | Giảm ảnh hưởng của độ lớn, nhưng không hoàn toàn miễn nhiễm |
| Hạn chế chính | Không nhận giá trị \(0\) hoặc âm | Không bảo đảm phân phối chuẩn | Có thể làm mất thông tin về khoảng cách giữa các giá trị |

**Ghi nhớ:** Box-Cox yêu cầu dữ liệu dương; Yeo-Johnson chấp nhận cả số âm và số \(0\); Quantile Transform biến đổi dựa trên thứ hạng và cho phép chọn phân phối đầu ra.

**Lưu ý khi thực hành:** Fit phép biến đổi trên tập huấn luyện rồi dùng cùng phép biến đổi đó cho tập validation và test để tránh rò rỉ dữ liệu.