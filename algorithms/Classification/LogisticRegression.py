import numpy as np

# Mô hình hồi quy Logistic nhị phân sử dụng hàm Sigmoid và Binary Cross-Entropy Loss.
class LogisticRegression:
    # Khởi tạo tốc độ học và số bước lặp tối ưu Gradient Descent.
    def __init__(self, lr=0.01, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    # Tính giá trị hàm Sigmoid: 1 / (1 + exp(-z)).
    def sigmoid(self, z):
        # Hướng dẫn:
        # 1. Giới hạn giá trị z để tránh tràn số (overflow).
        # 2. Trả về 1.0 / (1.0 + np.exp(-z)).
        raise NotImplementedError("Hãy tự cài đặt hàm sigmoid tại đây")

    # Huấn luyện mô hình Logistic Regression bằng Gradient Descent.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo weights = zeros(n_features), bias = 0.
        # 2. Trong mỗi vòng lặp:
        #    a. Tính tổ hợp tuyến tính z = X @ weights + bias.
        #    b. Tính xác suất dự đoán y_pred = sigmoid(z).
        #    c. Tính đạo hàm dw = (1/n) * X.T @ (y_pred - y), db = (1/n) * sum(y_pred - y).
        #    d. Cập nhật weights và bias theo hướng ngược gradient.
        # 3. Lưu trữ tham số tối ưu vào self.weights, self.bias.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán xác suất mẫu thuộc về lớp 1.
    def predict_proba(self, X):
        # Hướng dẫn:
        # 1. Tính z = X @ self.weights + self.bias.
        # 2. Trả về sigmoid(z).
        raise NotImplementedError("Hãy tự cài đặt hàm predict_proba tại đây")

    # Dự đoán nhãn nhị phân {0, 1} dựa trên ngưỡng xác suất threshold.
    def predict(self, X, threshold=0.5):
        # Hướng dẫn:
        # 1. Lấy xác suất từ self.predict_proba(X).
        # 2. Trả về mảng nhị phân: (probs >= threshold).astype(int).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    clf = LogisticRegression(lr=0.05)
    print('LogisticRegression initialized successfully.')
