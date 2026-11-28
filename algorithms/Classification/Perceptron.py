import numpy as np

# Mô hình Perceptron cổ điển của Rosenblatt cho bài toán phân loại nhị phân tuyến tính.
class Perceptron:
    # Khởi tạo tốc độ học và số vòng lặp tối đa.
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    # Cập nhật trọng số theo Perceptron Learning Rule khi có mẫu bị phân loại sai.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển nhãn y về dạng {-1, 1}.
        # 2. Khởi tạo weights = zeros(n_features), bias = 0.
        # 3. Lặp qua từng epoch:
        #    Với từng mẫu (x_i, y_i):
        #      a. Tính dự đoán: y_hat = 1 nếu (x_i @ weights + bias) >= 0 ngược lại -1.
        #      b. Nếu y_i * y_hat <= 0 (sai): weights += lr * y_i * x_i; bias += lr * y_i.
        # 4. Lưu trọng số vào self.weights, self.bias.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp cho các mẫu trong X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính tổ hợp tuyến tính z = X @ self.weights + self.bias.
        # 2. Trả về mảng nhãn 1 (nếu z >= 0) hoặc 0 (nếu z < 0).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    p = Perceptron(lr=0.1)
    print('Perceptron initialized successfully.')
