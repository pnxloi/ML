# Mean, Median, Mode Imputation

## 1. Mục đích

Xử lý các giá trị khuyết (*missing values*) bằng cách thay thế chúng thay vì xóa các dòng hoặc cột chứa dữ liệu khuyết.

Ba phương pháp cơ bản là Mean, Median và Mode Imputation.

## 2. Mean Imputation — Điền bằng trung bình

- **Cách làm:** Tính trung bình cộng của các giá trị đã biết trong cột, sau đó dùng kết quả để thay thế các giá trị khuyết.
- **Phù hợp:** Dữ liệu số có phân phối tương đối đối xứng, ít giá trị ngoại lai.
- **Điểm yếu:** Nhạy cảm với giá trị ngoại lai (*outliers*). Một vài giá trị quá lớn hoặc quá nhỏ có thể kéo trung bình về phía chúng.

## 3. Median Imputation — Điền bằng trung vị

- **Cách làm:** Sắp xếp các giá trị đã biết theo thứ tự tăng dần rồi chọn giá trị ở giữa.
  - Số lượng quan sát lẻ: Lấy giá trị chính giữa.
  - Số lượng quan sát chẵn: Lấy trung bình cộng của hai giá trị chính giữa.
- **Đặc điểm:** Median chia dữ liệu đã sắp xếp thành hai nửa, với số quan sát ở mỗi phía của trung vị xấp xỉ bằng nhau.
- **Ưu điểm:** Ít bị ảnh hưởng bởi giá trị ngoại lai hơn Mean.
- **Phù hợp:** Dữ liệu số có phân phối lệch hoặc chứa giá trị ngoại lai.

## 4. Mode Imputation — Điền bằng giá trị xuất hiện nhiều nhất

- **Cách làm:** Tìm giá trị xuất hiện nhiều lần nhất trong cột và dùng giá trị đó để thay thế các giá trị khuyết.
- **Phù hợp:** Dữ liệu phân loại (*categorical*), chẳng hạn nghề nghiệp, màu sắc hoặc loại sản phẩm.
- **Lưu ý:** Có thể áp dụng cho dữ liệu số, nhưng cần cân nhắc ý nghĩa của dữ liệu. Nếu nhiều giá trị cùng có tần suất cao nhất, mode có thể không duy nhất.

## 5. Cái giá phải trả khi Imputation

- **Giảm phương sai:** Khi nhiều giá trị khuyết được thay bằng cùng một giá trị Mean, Median hoặc Mode, dữ liệu sau xử lý có thể ít biến thiên hơn dữ liệu ban đầu.
- **Tạo Spike trên biểu đồ:** Nhiều quan sát cùng nhận một giá trị thay thế có thể tạo thành đỉnh bất thường trên histogram hoặc biểu đồ phân phối.
- **Làm sai lệch mối quan hệ giữa các đặc trưng:** Imputation đơn giản có thể làm thay đổi tương quan và các mối quan hệ thống kê giữa những biến.
- **Không phản ánh đầy đủ sự bất định:** Giá trị được điền chỉ là giá trị thay thế, không phải giá trị thực sự đã bị thiếu.

**Ghi nhớ:** Mean nhạy với outliers; Median bền vững hơn trước outliers; Mode phù hợp với dữ liệu phân loại. Cả ba đều đơn giản, nhưng cần kiểm tra ảnh hưởng của việc điền khuyết đến phân phối dữ liệu.