import numpy as np

# Cây phân loại và hồi quy nhị phân CART (Classification and Regression Trees).
class CART:
    # Khởi tạo loại tác vụ (classification/regression), độ sâu và số mẫu tối thiểu.
    def __init__(self, task='classification', max_depth=10, min_samples_split=2):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    # Xây dựng cây nhị phân CART sử dụng Gini Index (cho phân loại) hoặc MSE (cho hồi quy).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Duyệt qua tất cả các đặc trưng và mọi ngưỡng chia nhị phân khả dĩ.
        # 2. Chọn điểm cắt phân đôi tập dữ liệu làm giảm thiểu Gini hoặc MSE tốt nhất.
        # 3. Tạo 2 nút con và đệ quy đến khi đạt điều kiện dừng.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị mục tiêu bằng cây nhị phân CART.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Cho từng mẫu duyệt qua các nhánh nhị phân (<= ngưỡng rẽ trái, > ngưỡng rẽ phải).
        # 2. Trả về kết quả tại lá.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    cart = CART()
    print('CART initialized successfully.')
