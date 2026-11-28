import numpy as np

# Thuật toán cây quyết định C4.5 cải tiến từ ID3 với tiêu chí Gain Ratio và xử lý biến liên tục.
class C45:
    # Khởi tạo độ sâu tối đa cho cây C4.5.
    def __init__(self, max_depth=10):
        self.max_depth = max_depth
        self.tree_ = None

    # Xây dựng cây C4.5 sử dụng tỷ số độ lợi thông tin (Gain Ratio) để tránh thiên vị thuộc tính nhiều giá trị.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Xử lý thuộc tính liên tục bằng cách sắp xếp và thử các ngưỡng cắt trung điểm.
        # 2. Tính Split Information và Gain Ratio cho từng thuộc tính.
        # 3. Chọn thuộc tính có Gain Ratio cao nhất vượt ngưỡng trung bình.
        # 4. Đệ quy phân nhánh và áp dụng tỉa cành (pruning) nếu cần.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn theo cây quyết định C4.5.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Duyệt cây từ nút gốc dựa trên các điều kiện so sánh.
        # 2. Trả về nhãn dự đoán tại nút lá.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    c45 = C45()
    print('C45 initialized successfully.')
