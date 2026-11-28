import numpy as np

# Tạo các đặc trưng tương tác và đa thức từ các đặc trưng bậc thấp.
class PolynomialFeatures:
    # Khởi tạo bậc đa thức và tùy chọn thêm cột hệ số tự do (bias).
    def __init__(self, degree=2, include_bias=True):
        self.degree = degree
        self.include_bias = include_bias

    # Xác định cấu trúc tổ hợp các đặc trưng đầu ra.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Ghi nhận số lượng đặc trưng đầu vào.
        # 2. Tạo danh sách các tổ hợp chỉ số với tổng bậc <= degree.
        # 3. Trả về self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tạo ma trận đặc trưng mở rộng gồm các số hạng đa thức và tích chéo.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo danh sách các cột kết quả (bổ sung cột 1 nếu include_bias=True).
        # 2. Tính tích các lũy thừa của từng tổ hợp đặc trưng.
        # 3. Nối các cột lại thành ma trận 2D và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    poly = PolynomialFeatures(degree=2)
    print('PolynomialFeatures initialized successfully.')
