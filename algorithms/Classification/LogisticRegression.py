import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import one_hot, sigmoid, softmax


# Hồi quy Logistic cho phân loại nhị phân (Sigmoid) và đa lớp (Softmax) có điều chuẩn L2.
class LogisticRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo tốc độ học, số vòng lặp tối đa, hệ số điều chuẩn L2 và ngưỡng hội tụ.
    def __init__(self, lr=0.1, max_iters=1000, l2_reg=0.0, tol=1e-6):
        self.lr = lr
        self.max_iters = max_iters
        self.l2_reg = l2_reg
        self.tol = tol
        self.classes_ = None
        self.weights_ = None
        self.bias_ = None

    # Tối ưu hóa Cross-Entropy cộng phạt L2 bằng Gradient Descent.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)

        if k == 2:
            self.weights_ = np.zeros(d, dtype=float)
            self.bias_ = 0.0
            for _ in range(self.max_iters):
                p = sigmoid(X @ self.weights_ + self.bias_)
                diff = p - y_idx
                dw = (X.T @ diff) / n + self.l2_reg * self.weights_
                db = float(np.mean(diff))
                self.weights_ -= self.lr * dw
                self.bias_ -= self.lr * db
                if np.linalg.norm(dw) < self.tol:
                    break
        else:
            Y_oh = one_hot(y_idx, k)
            self.weights_ = np.zeros((d, k), dtype=float)
            self.bias_ = np.zeros(k, dtype=float)
            for _ in range(self.max_iters):
                P = softmax(X @ self.weights_ + self.bias_, axis=1)
                diff = P - Y_oh
                dw = (X.T @ diff) / n + self.l2_reg * self.weights_
                db = np.mean(diff, axis=0)
                self.weights_ -= self.lr * dw
                self.bias_ -= self.lr * db
                if np.linalg.norm(dw) < self.tol:
                    break
        return self

    # Dự đoán phân phối xác suất hậu nghiệm cho từng lớp.
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        logits = X @ self.weights_ + self.bias_
        if len(self.classes_) == 2:
            p1 = sigmoid(logits)
            return np.column_stack([1.0 - p1, p1])
        return softmax(logits, axis=1)

    # Dự đoán nhãn lớp có xác suất cao nhất.
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.8, (30, 2)), rng.normal(2, 0.8, (30, 2))])
    y = np.array([0] * 30 + [1] * 30)
    clf = LogisticRegression(lr=0.2).fit(X, y)
    print("Logistic acc:", float(np.mean(clf.predict(X) == y)))
