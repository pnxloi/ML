import numpy as np

# Thuật toán Gradient Boosting huấn luyện tuần tự các cây quyết định khớp với phần dư (residual/pseudo-residual).
class GradientBoosting:
    # Khởi tạo số lượng cây boosting, tốc độ học và độ sâu tối đa của từng cây con.
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_pred = None
        self.trees = []

    # Huấn luyện mô hình boosting bằng cách khớp từng cây với gradient âm của hàm mất mát.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo dự đoán ban đầu (ví dụ: giá trị trung bình y cho hồi quy).
        # 2. Lặp qua n_estimators:
        #    a. Tính phần dư âm (pseudo-residuals): r = -(d Loss / d y_hat).
        #    b. Huấn luyện một cây hồi quy nhỏ khớp với r.
        #    c. Tính hệ số tối ưu tại các nút lá của cây.
        #    d. Cập nhật dự đoán tổng thể và lưu cây vào danh sách.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán bằng tổng tích lũy: init_pred + lr * sum(tree(X)).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo kết quả bằng self.init_pred.
        # 2. Cộng dồn kết quả dự đoán từ từng cây có nhân với learning_rate.
        # 3. Trả về mảng dự đoán cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    gb = GradientBoosting(n_estimators=20)
    print('GradientBoosting initialized successfully.')
