import numpy as np

# Điền giá trị bị khuyết dựa trên các láng giềng gần nhất (Multivariate Imputation).
class KNNImputer:
    # Khởi tạo số lượng láng giềng k và hàm tính khoảng cách.
    def __init__(self, n_neighbors=5, metric='nan_euclidean'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.X_fit_ = None

    # Lưu trữ dữ liệu tham chiếu phục vụ tìm kiếm láng giềng.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Kiểm tra X và lưu bản sao vào self.X_fit_.
        # 2. Trả về chính self.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Điền giá trị khuyết dựa trên trung bình có trọng số của k láng giềng gần nhất.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Với từng mẫu có giá trị khuyết trong X, tính khoảng cách tới các mẫu trong self.X_fit_ bỏ qua vị trí NaN.
        # 2. Xác định k láng giềng gần nhất có giá trị hợp lệ ở đặc trưng bị khuyết.
        # 3. Điền giá trị bằng trung bình (hoặc trung bình trọng số) của các láng giềng.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    imputer = KNNImputer(n_neighbors=3)
    print('KNNImputer initialized successfully.')
