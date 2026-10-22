# Multivariate Imputation — Điền khuyết đa biến

**Mục đích:** Sử dụng thông tin từ các đặc trưng khác để ước lượng giá trị bị khuyết, thay vì chỉ dựa vào chính cột đó.

## KNN Imputer

- **Ý tưởng:** Tìm những mẫu dữ liệu gần giống mẫu đang bị khuyết dựa trên các đặc trưng có thể so sánh được.
- **Cách làm:** Xác định \(K\) láng giềng gần nhất có giá trị đã biết tại đặc trưng cần điền, sau đó lấy trung bình các giá trị đó để điền vào ô khuyết.
- **Lưu ý:** Với dữ liệu phân loại hoặc khi sử dụng khoảng cách và trọng số khác nhau, cách tổng hợp giá trị có thể khác. Việc chuẩn hóa thang đo cũng quan trọng khi các đặc trưng có đơn vị hoặc độ lớn khác nhau.

## MICE — Multiple Imputation by Chained Equations

- **Ý tưởng:** Sử dụng các đặc trưng khác để dự đoán giá trị bị khuyết thông qua các mô hình thống kê hoặc Machine Learning.
- **Cách làm:** Lần lượt chọn từng đặc trưng có giá trị khuyết làm biến cần dự đoán, dùng các đặc trưng còn lại làm biến đầu vào để xây dựng mô hình, rồi cập nhật các giá trị khuyết qua nhiều vòng lặp.
- **Đặc điểm:** Quá trình dự đoán được lặp lại để các giá trị điền có thể được cập nhật dựa trên những ước lượng mới của các đặc trưng khác.
- **Lưu ý:** MICE theo nghĩa đầy đủ thường tạo ra nhiều bộ dữ liệu đã điền khuyết để phản ánh sự bất định của quá trình ước lượng. Một số triển khai thực tế chỉ tạo ra một bộ dữ liệu hoàn chỉnh.