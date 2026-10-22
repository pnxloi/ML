### I. BẢN CHẤT LÝ THUYẾT VÀ SO SÁNH

Khác với Filter Methods, **Wrapper Methods** sử dụng hiệu năng của mô hình ML để đánh giá các tập con đặc trưng, thường thông qua Cross-validation. Các phương pháp này tìm kiếm tổ hợp đặc trưng nhưng có thể tốn nhiều chi phí tính toán.

| **Thuật toán** | **Cơ chế tìm kiếm** | **Tiêu chí đánh giá** | **Độ phức tạp** |
|---|---|---|---|
| **RFE** (*Recursive Feature Elimination*) | **Loại bỏ dần:** Huấn luyện mô hình, loại đặc trưng kém quan trọng nhất rồi lặp lại. | Trọng số mô hình hoặc Feature Importance. | Phụ thuộc số vòng lặp và chi phí huấn luyện. |
| **SFS** (*Sequential Forward Selection*) | **Thêm dần:** Bắt đầu từ tập rỗng, mỗi bước thêm đặc trưng giúp cải thiện điểm số nhiều nhất. | Điểm đánh giá mô hình, thường dùng Cross-validation. | Cao khi có nhiều đặc trưng; số lần đánh giá tăng theo từng bước. |
| **SBS** (*Sequential Backward Selection*) | **Loại bỏ dần:** Bắt đầu với toàn bộ đặc trưng, mỗi bước bỏ biến ít làm giảm hoặc giúp cải thiện hiệu năng. | Điểm đánh giá mô hình sau khi bỏ từng đặc trưng. | Có thể tốn kém khi số đặc trưng ban đầu lớn. |

**Lưu ý:** RFE cần mô hình cung cấp độ quan trọng của đặc trưng. SFS và SBS thường đánh giá trực tiếp hiệu năng của các tập con. Cả ba phương pháp đều có thể tốn kém hơn Filter Methods.