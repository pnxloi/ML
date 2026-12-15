import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Lớp cơ sở chung cho hồi quy tuyến tính có điều chuẩn tối ưu bằng Gradient Descent.
class _RegularizedLinearBase(BaseEstimator, PredictorMixin):
    # Khởi tạo cường độ điều chuẩn alpha, tốc độ học và số vòng lặp.
    def __init__(self, alpha=1.0, learning_rate=0.01, n_iters=1000):
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights_ = None
        self.bias_ = 0.0

    # Trả về đạo hàm thành phần phạt điều chuẩn theo trọng số (không phạt bias).
    def _penalty_grad(self, w):
        return np.zeros_like(w)

    # Khớp trọng số và bias bằng Gradient Descent trên MSE cộng hàm phạt.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        self.weights_ = np.zeros(d, dtype=float)
        self.bias_ = 0.0
        for _ in range(self.n_iters):
            err = X @ self.weights_ + self.bias_ - y
            dw = (X.T @ err + self._penalty_grad(self.weights_)) / n
            db = float(np.mean(err))
            self.weights_ -= self.learning_rate * dw
            self.bias_ -= self.learning_rate * db
        return self

    # Dự đoán giá trị đầu ra tuyến tính.
    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.weights_ + self.bias_


# Hồi quy Ridge với điều chuẩn L2 hỗ trợ nghiệm đóng ổn định hoặc Gradient Descent.
class RidgeRegression(_RegularizedLinearBase):
    # Khởi tạo hệ số phạt L2 và tùy chọn phương pháp giải ('closed_form' hoặc 'gd').
    def __init__(self, alpha=1.0, solver="closed_form", learning_rate=0.01, n_iters=1000):
        super().__init__(alpha=alpha, learning_rate=learning_rate, n_iters=n_iters)
        self.solver = solver

    # Tính gradient phạt L2 theo trọng số.
    def _penalty_grad(self, w):
        return self.alpha * w

    # Giải nghiệm đóng (X^T X + alpha*I) w = X^T y (không phạt bias) hoặc dùng GD.
    def fit(self, X, y):
        if self.solver != "closed_form":
            return super().fit(X, y)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        X_b = np.hstack([np.ones((X.shape[0], 1)), X])
        reg = self.alpha * np.eye(X_b.shape[1])
        reg[0, 0] = 0.0
        theta = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y)
        self.bias_ = float(theta[0])
        self.weights_ = theta[1:]
        return self


# Hồi quy Lasso với điều chuẩn L1 tạo nghiệm thưa bằng subgradient.
class LassoRegression(_RegularizedLinearBase):
    # Tính subgradient phạt L1 theo trọng số.
    def _penalty_grad(self, w):
        return self.alpha * np.sign(w)


# Hồi quy Elastic Net kết hợp đồng thời phạt L1 và L2 theo tỷ lệ l1_ratio.
class ElasticNet(_RegularizedLinearBase):
    # Khởi tạo cường độ điều chuẩn alpha, tỷ lệ l1_ratio in [0, 1] và cấu hình GD.
    def __init__(self, alpha=1.0, l1_ratio=0.5, learning_rate=0.01, n_iters=1000):
        super().__init__(alpha=alpha, learning_rate=learning_rate, n_iters=n_iters)
        self.l1_ratio = l1_ratio

    # Tính tổ hợp subgradient phạt L1 và gradient phạt L2.
    def _penalty_grad(self, w):
        return self.alpha * (self.l1_ratio * np.sign(w) + (1.0 - self.l1_ratio) * w)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = 3.0 * X[:, 0] - 1.5 * X[:, 2] + 0.1 * rng.normal(size=80)
    for cls in (RidgeRegression, LassoRegression, ElasticNet):
        m = cls(alpha=1.0).fit(X, y)
        print(cls.__name__, np.round(m.weights_, 3))
