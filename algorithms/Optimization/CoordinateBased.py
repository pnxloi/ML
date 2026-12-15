import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Toán tử ngưỡng mềm Soft-Thresholding nghiệm đóng cho phạt chuẩn L1.
def soft_threshold(z, gamma):
    return np.sign(z) * np.maximum(np.abs(z) - gamma, 0.0)


# Hồi quy Lasso tối ưu bằng Coordinate Descent với cập nhật phần dư O(N) mỗi tọa độ.
class CoordinateDescent(BaseEstimator, PredictorMixin):
    # Khởi tạo hệ số phạt L1 alpha, số vòng lặp tối đa và ngưỡng dừng.
    def __init__(self, alpha=0.1, max_iters=1000, tol=1e-5):
        self.alpha = alpha
        self.max_iters = max_iters
        self.tol = tol
        self.weights_ = None
        self.bias_ = 0.0

    # Cập nhật tuần tự từng tọa độ trọng số theo toán tử Soft-Thresholding.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        w = np.zeros(d, dtype=float)
        bias = float(np.mean(y))
        residual = y - bias
        col_sq = np.sum(X ** 2, axis=0)

        for _ in range(self.max_iters):
            w_prev = w.copy()
            for j in range(d):
                if col_sq[j] < 1e-12:
                    continue
                residual += X[:, j] * w[j]
                rho = float(np.dot(X[:, j], residual))
                w[j] = soft_threshold(rho, n * self.alpha) / col_sq[j]
                residual -= X[:, j] * w[j]
            bias_delta = float(np.mean(residual))
            bias += bias_delta
            residual -= bias_delta
            if np.max(np.abs(w - w_prev)) < self.tol:
                break

        self.weights_ = w
        self.bias_ = bias
        return self

    # Dự đoán giá trị đầu ra tuyến tính.
    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.weights_ + self.bias_


# Thuật toán Proximal Gradient Descent (ISTA / FISTA) tối ưu hóa hàm lồi tách f(w) + l1_reg * ||w||_1.
class ProximalGradientDescent:
    # Khởi tạo bước học, hệ số phạt L1, cờ tăng tốc FISTA, số vòng lặp và ngưỡng dừng.
    def __init__(self, lr=0.01, l1_reg=0.1, accelerated=True, max_iters=1000, tol=1e-6):
        self.lr = lr
        self.l1_reg = l1_reg
        self.accelerated = accelerated
        self.max_iters = max_iters
        self.tol = tol

    # Cực tiểu hóa f(w) + l1_reg * ||w||_1 với grad_f là đạo hàm phần trơn.
    def minimize(self, w_init, grad_f):
        w = np.array(w_init, dtype=float, copy=True)
        y = w.copy()
        t = 1.0
        for _ in range(self.max_iters):
            w_next = soft_threshold(y - self.lr * np.asarray(grad_f(y), dtype=float), self.lr * self.l1_reg)
            if np.linalg.norm(w_next - w) < self.tol:
                return w_next
            if self.accelerated:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
                y = w_next + ((t - 1.0) / t_next) * (w_next - w)
                t = t_next
            else:
                y = w_next
            w = w_next
        return w


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 2] + 0.1 * rng.normal(size=80)
    cd = CoordinateDescent(alpha=0.1).fit(X, y)
    print("CoordinateDescent weights:", np.round(cd.weights_, 3))
