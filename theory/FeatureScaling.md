# Feature Scaling — Co giãn thang đo

**Mục đích:** Đưa các đặc trưng về những thang đo phù hợp để tránh việc các biến có giá trị số lớn chi phối quá mức quá trình học của mô hình.

| Tiêu chí | Min-Max Scaler | Standard Scaler (Z-score) | Robust Scaler |
|---|---|---|---|
| **Công thức** | \(x'=\dfrac{x-x_{\min}}{x_{\max}-x_{\min}}\) | \(x'=\dfrac{x-\mu}{\sigma}\) | \(x'=\dfrac{x-Q_2}{Q_3-Q_1}=\dfrac{x-\text{Median}}{\text{IQR}}\) |
| **Cách hoạt động** | Dịch chuyển và co giãn dữ liệu dựa trên giá trị nhỏ nhất và lớn nhất. | Dịch chuyển dữ liệu theo Mean và chia cho Standard Deviation. | Dịch chuyển theo Median và chia cho Interquartile Range (IQR). |
| **Miền giá trị** | Thường nằm trong \([0,1]\), hoặc khoảng \([a,b]\) nếu cấu hình khoảng đầu ra khác. | Không giới hạn; Mean bằng \(0\), Standard Deviation bằng \(1\) trên dữ liệu dùng để fit (nếu độ lệch chuẩn khác \(0\)). | Không giới hạn; Median bằng \(0\), IQR bằng \(1\) trên dữ liệu dùng để fit (nếu IQR khác \(0\)). |
| **Ứng xử với Outlier** | Kém: giá trị cực trị có thể kéo giãn khoảng Min–Max, khiến phần lớn dữ liệu tập trung trong một khoảng hẹp. | Kém: Mean và Standard Deviation nhạy cảm với giá trị cực trị. | Tốt hơn: Median và IQR ít nhạy cảm với giá trị cực trị hơn Mean và Standard Deviation. |
| **Ứng dụng phù hợp** | Dữ liệu cần giới hạn thang đo, chẳng hạn pixel ảnh; KNN, K-Means và Neural Networks trong những trường hợp phù hợp. | Logistic Regression, Linear Regression có regularization, SVM, PCA và MLP khi các đặc trưng có thang đo khác nhau. | Dữ liệu bảng có nhiều giá trị ngoại lai, chẳng hạn dữ liệu tài chính hoặc y tế, khi các giá trị này cần được giữ lại. |

## Lưu ý quan trọng

- **Min-Max Scaler:** Giá trị nằm trong khoảng quy định khi biến đổi dữ liệu dùng để fit. Dữ liệu mới có thể nằm ngoài khoảng đó nếu vượt Min hoặc Max đã học.
- **Standard Scaler:** Không loại bỏ outlier và không biến phân phối dữ liệu thành phân phối chuẩn.
- **Robust Scaler:** Giảm ảnh hưởng của outlier lên các thống kê dùng để scale, nhưng không xóa outlier hay bảo đảm dữ liệu sau biến đổi không bị ảnh hưởng bởi chúng.
- **Data Leakage:** Chỉ fit scaler trên tập huấn luyện (*training set*), sau đó dùng scaler đã fit để transform tập validation và test.

**Ghi nhớ:** Min-Max dựa vào Min–Max; Standard dựa vào Mean–Standard Deviation; Robust dựa vào Median–IQR.