### I. BẢN CHẤT LÝ THUYẾT VÀ BẢNG SO SÁNH

Các phương pháp lọc (*Filter Methods*) đánh giá đặc trưng dựa trên thống kê hoặc lý thuyết thông tin, độc lập với mô hình ML cụ thể. Chúng thường nhanh và phù hợp với dữ liệu nhiều chiều.

| **Thuật toán** | **Loại đặc trưng (X)** | **Loại mục tiêu (y)** | **Bản chất toán học** |
|---|---|---|---|
| **Variance Threshold** | Số liên tục / Nhị phân | Không cần \(y\) (*Unsupervised*) | Loại đặc trưng có phương sai thấp hơn ngưỡng. Đặc trưng gần như không thay đổi thường ít khả năng phân biệt mẫu. |
| **ANOVA F-test** | Số liên tục | Phân loại (*Categorical*) | So sánh phương sai giữa các nhóm với phương sai trong nhóm: \(F=\frac{MSB}{MSW}\). \(F\) lớn cho thấy trung bình các nhóm có sự khác biệt rõ hơn. |
| **Chi-square (\(\chi^2\))** | Phân loại / Đếm không âm | Phân loại (*Categorical*) | Đo độ lệch giữa tần suất quan sát \(O\) và kỳ vọng \(E\): \(\chi^2=\sum\frac{(O-E)^2}{E}\). Giá trị lớn cho thấy bằng chứng về mối liên hệ giữa đặc trưng và nhãn. |
| **Mutual Information** | Rời rạc hoặc số liên tục | Phân loại hoặc số liên tục | Đo lượng thông tin chung giữa \(X\) và \(Y\): \(I(X;Y)=H(X)+H(Y)-H(X,Y)\). Có thể phát hiện quan hệ phi tuyến, nhưng khả năng ước lượng phụ thuộc dữ liệu và phương pháp tính. |

**Lưu ý:**
- Chi-square yêu cầu dữ liệu đặc trưng không âm; với đặc trưng số liên tục, thường cần rời rạc hóa trước.
- ANOVA F-test đánh giá khác biệt về trung bình giữa các nhóm, không khẳng định các lớp được phân tách hoàn toàn.
- Các phương pháp Filter thường đánh giá từng đặc trưng riêng lẻ nên có thể bỏ sót tương tác giữa các đặc trưng.