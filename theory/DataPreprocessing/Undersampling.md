# Imbalanced Learning — Undersampling

**Mục đích:** Giảm số lượng mẫu của lớp đa số nhằm giảm mất cân bằng giữa các lớp. Một số phương pháp đồng thời loại bỏ các mẫu nhiễu hoặc làm rõ ranh giới giữa các lớp.

## Tomek Links

- **Ý tưởng:** Khi hai điểm thuộc hai lớp khác nhau là láng giềng gần nhất của nhau, chúng tạo thành một cặp Tomek Link.
- **Ý nghĩa:** Cặp điểm này thường nằm gần ranh giới giữa các lớp. Trong một số trường hợp, chúng có thể phản ánh vùng chồng lấn giữa hai lớp hoặc sự xuất hiện của mẫu nhiễu.
- **Cách sử dụng trong Undersampling:** Có thể loại bỏ điểm thuộc lớp đa số trong cặp Tomek Link để giảm số lượng mẫu lớp này và làm rõ ranh giới giữa các lớp.
- **Lưu ý:** Không phải mọi cặp Tomek Link đều chứa điểm nhiễu; việc hai điểm gần nhau và khác lớp không đủ để kết luận rằng một trong hai điểm là outlier.

## ENN — Edited Nearest Neighbors

- **Ý tưởng:** Kiểm tra xem nhãn của một điểm có phù hợp với nhãn của các láng giềng gần nhất hay không.
- **Cách làm:** Xác định \(k\) láng giềng gần nhất của điểm \(x_i\), sau đó so sánh nhãn của \(x_i\) với nhãn đa số trong nhóm láng giềng này.
- **Quy tắc loại bỏ:** Nếu nhãn của \(x_i\) khác nhãn đa số của các láng giềng, điểm đó có thể bị loại bỏ.
- **Trong Undersampling:** Có thể chỉ loại bỏ các điểm thuộc lớp đa số bị phân loại không phù hợp với láng giềng, hoặc áp dụng quy tắc loại bỏ rộng hơn cho cả hai lớp, tùy biến thể và cấu hình.
- **Lưu ý:** Điểm bị loại bỏ không nhất thiết là nhiễu hoặc outlier. Nó cũng có thể là một mẫu hợp lệ nằm gần ranh giới giữa các lớp.