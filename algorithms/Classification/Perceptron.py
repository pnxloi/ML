import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Bộ phân loại tuyến tính Perceptron hỗ trợ biến thể cổ điển và Averaged Perceptron.
class Perceptron(BaseEstimator, PredictorMixin):
    # Khởi tạo tốc độ học, số epoch tối đa và cờ kích hoạt Averaged Perceptron.
    def __init__(self, lr=1.0, max_epochs=1000, averaged=False):
        self.lr = lr
        self.max_epochs = max_epochs
        self.averaged = averaged
        self.classes_ = None
        self.weights_ = None
        self.bias_ = 0.0

    # Cập nhật siêu phẳng phân tách mỗi khi gặp mẫu phân loại sai.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_signed = np.where(y_idx == 1, 1.0, -1.0)
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        b = 0.0
        w_acc = np.zeros(d, dtype=float)
        b_acc = 0.0
        steps = 0

        for _ in range(self.max_epochs):
            errors = 0
            for i in range(n):
                steps += 1
                if y_signed[i] * (float(np.dot(X[i], w)) + b) <= 0.0:
                    w += self.lr * y_signed[i] * X[i]
                    b += self.lr * y_signed[i]
                    errors += 1
                if self.averaged:
                    w_acc += w
                    b_acc += b
            if errors == 0:
                break

        self.weights_ = (w_acc / max(steps, 1)) if self.averaged else w
        self.bias_ = (b_acc / max(steps, 1)) if self.averaged else b
        return self

    # Dự đoán nhãn lớp dựa trên dấu của hàm quyết định tuyến tính.
    def predict(self, X):
        scores = np.asarray(X, dtype=float) @ self.weights_ + self.bias_
        return self.classes_[(scores >= 0.0).astype(int)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.5, (25, 2)), rng.normal(2, 0.5, (25, 2))])
    y = np.array([0] * 25 + [1] * 25)
    print("Perceptron acc:", float(np.mean(Perceptron(averaged=True).fit(X, y).predict(X) == y)))
