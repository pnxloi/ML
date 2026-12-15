import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import add_bias


# Hồi quy Tuyến tính (OLS) hỗ trợ giải nghiệm đóng (Normal Equation/SVD) hoặc Gradient Descent.
class LinearRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo phương pháp giải ('closed_form' hoặc 'gd'), tốc độ học và số vòng lặp.
    def __init__(self, solver="closed_form", learning_rate=0.01, n_iters=1000):
        self.solver = solver
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights_ = None
        self.bias_ = 0.0

    # Khớp hệ số tuyến tính cực tiểu hóa tổng bình phương sai số MSE.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        if self.solver == "closed_form":
            theta, *_ = np.linalg.lstsq(add_bias(X), y, rcond=None)
            self.bias_ = float(theta[0])
            self.weights_ = theta[1:]
            return self

        self.weights_ = np.zeros(d, dtype=float)
        self.bias_ = 0.0
        for _ in range(self.n_iters):
            err = X @ self.weights_ + self.bias_ - y
            self.weights_ -= self.learning_rate * (X.T @ err) / n
            self.bias_ -= self.learning_rate * float(np.mean(err))
        return self

    # Dự đoán giá trị đầu ra tuyến tính X @ weights_ + bias_.
    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.weights_ + self.bias_


# Hồi quy Đa thức mở rộng không gian lũy thừa bậc 1..degree rồi ủy quyền khớp cho LinearRegression.
class PolynomialRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo bậc đa thức và cấu hình bộ giải hồi quy tuyến tính bên trong.
    def __init__(self, degree=2, solver="closed_form", learning_rate=0.01, n_iters=1000):
        self.degree = degree
        self.model_ = LinearRegression(solver=solver, learning_rate=learning_rate, n_iters=n_iters)

    # Biến đổi ma trận X thành các cột lũy thừa từ bậc 1 đến degree.
    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.hstack([X ** p for p in range(1, self.degree + 1)])

    # Khớp mô hình hồi quy trên không gian đa thức mở rộng.
    def fit(self, X, y):
        self.model_.fit(self._transform(X), y)
        return self

    # Dự đoán giá trị mục tiêu trên không gian đa thức mở rộng.
    def predict(self, X):
        return self.model_.predict(self._transform(X))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(60, 1))
    y = 1.5 + 2.0 * X[:, 0] - 0.8 * X[:, 0] ** 2 + 0.05 * rng.normal(size=60)
    lr = LinearRegression().fit(X, y)
    pr = PolynomialRegression(degree=2).fit(X, y)
    print("Linear MSE:", round(float(np.mean((lr.predict(X) - y) ** 2)), 4))
    print("Poly MSE:", round(float(np.mean((pr.predict(X) - y) ** 2)), 4))
