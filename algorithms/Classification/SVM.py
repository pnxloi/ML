import numpy as np

# Máy vector hỗ trợ (Support Vector Machine) tối ưu hóa khoảng phân cách mềm với Hinge Loss.
class SupportVectorMachine:
    # Khởi tạo tốc độ học, tham số điều chuẩn L2 và số bước lặp tối ưu Gradient Descent.
    def __init__(self, lr=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    # Tối ưu hóa trọng số w và bias b bằng Subgradient Descent trên Hinge Loss.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển đổi nhãn y thành {-1, 1}.
        # 2. Khởi tạo w = zeros(n_features), b = 0.
        # 3. Lặp qua các epoch:
        #    Với từng mẫu (x_i, y_i):
        #      Điều kiện biên: y_i * (x_i @ w - b) >= 1:
        #        w -= lr * (2 * lambda_param * w)
        #      Ngược lại (vi phạm biên):
        #        w -= lr * (2 * lambda_param * w - y_i * x_i); b -= lr * y_i.
        # 4. Lưu kết quả vào self.w, self.b.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn nhị phân cho tập dữ liệu X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách có dấu: sign(X @ self.w - self.b).
        # 2. Ánh xạ nhãn {-1, 1} về {0, 1} và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    svm = SupportVectorMachine()
    print('SupportVectorMachine initialized successfully.')
