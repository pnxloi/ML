import numpy as np


# Bộ phân loại tuyến tính Perceptron cổ điển và biến thể Averaged Perceptron tăng tính tổng quát.
class Perceptron:
    # Khởi tạo tốc độ học, số epoch tối đa và tùy chọn dùng Averaged Perceptron.
    def __init__(self, lr=1.0, max_epochs=1000, averaged=False):
        self.lr = lr
        self.max_epochs = max_epochs
        self.averaged = averaged
        self.weights_ = None
        self.bias_ = 0.0

    # Cập nhật siêu phẳng phân tách mỗi khi gặp mẫu phân loại sai y_i * (w^T x_i + b) <= 0.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển nhãn y về {-1, +1}; khởi tạo w = zeros(d), b = 0.0 (và bộ tích lũy w_avg, b_avg nếu averaged=True).
        # 2. Lặp tối đa self.max_epochs: đếm số lỗi trong epoch.
        # 3. Với từng mẫu (x_i, y_i): nếu y_i * (x_i @ w + b) <= 0 thì w += lr * y_i * x_i, b += lr * y_i.
        # 4. Nếu averaged=True, tích lũy trọng số theo thời gian sống; dừng sớm nếu epoch có 0 lỗi.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp nhị phân dựa trên dấu của hàm quyết định tuyến tính.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính scores = X @ self.weights_ + self.bias_.
        # 2. Trả về nhãn tương ứng (scores >= 0 -> 1, ngược lại 0 hoặc -1 theo quy ước nhãn gốc).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(Perceptron())
