import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import pairwise_sq_dists, sigmoid


# Hồi quy Quá trình Gaussian (GPR) giải hậu nghiệm chính xác bằng phân rã Cholesky và Log Marginal Likelihood.
class GaussianProcessRegressor(BaseEstimator, PredictorMixin):
    # Khởi tạo tham số nhân RBF (length_scale, signal_var) và phương sai nhiễu quan sát.
    def __init__(self, length_scale=1.0, signal_var=1.0, noise_var=1e-4):
        self.length_scale = length_scale
        self.signal_var = signal_var
        self.noise_var = noise_var
        self.X_train_ = None
        self.y_train_ = None
        self.L_ = None
        self.alpha_ = None

    # Tính ma trận hiệp phương sai RBF giữa X1 và X2.
    def _kernel(self, X1, X2):
        sq = pairwise_sq_dists(X1, X2)
        return self.signal_var * np.exp(-0.5 * sq / (self.length_scale ** 2))

    # Phân rã Cholesky ma trận Gram điều chuẩn và giải hệ tam giác tìm alpha.
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float).ravel()
        K = self._kernel(self.X_train_, self.X_train_) + self.noise_var * np.eye(self.X_train_.shape[0])
        self.L_ = np.linalg.cholesky(K)
        z = np.linalg.solve(self.L_, self.y_train_)
        self.alpha_ = np.linalg.solve(self.L_.T, z)
        return self

    # Dự đoán kỳ vọng hậu nghiệm (và độ lệch chuẩn dự đoán nếu return_std=True).
    def predict(self, X_star, return_std=False):
        X_star = np.asarray(X_star, dtype=float)
        K_s = self._kernel(self.X_train_, X_star)
        mu = K_s.T @ self.alpha_
        if not return_std:
            return mu
        v = np.linalg.solve(self.L_, K_s)
        var = self.signal_var - np.sum(v ** 2, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0))

    # Tính Log Marginal Likelihood (Evidence) phục vụ chọn siêu tham số Type-II ML.
    def log_marginal_likelihood(self):
        n = self.y_train_.shape[0]
        return float(-0.5 * np.dot(self.y_train_, self.alpha_) - np.sum(np.log(np.diag(self.L_))) - 0.5 * n * np.log(2.0 * np.pi))


# Phân loại Quá trình Gaussian (GPC) nhị phân sử dụng xấp xỉ Laplace cho hàm ẩn.
class GaussianProcessClassifier(BaseEstimator, PredictorMixin):
    # Khởi tạo tham số nhân RBF và cấu hình lặp Newton tìm mode hậu nghiệm.
    def __init__(self, length_scale=1.0, signal_var=1.0, max_iters=30, tol=1e-6):
        self.length_scale = length_scale
        self.signal_var = signal_var
        self.max_iters = max_iters
        self.tol = tol
        self.X_train_ = None
        self.y_train_ = None
        self.pi_hat_ = None
        self.W_sr_ = None
        self.L_ = None

    # Tính ma trận hiệp phương sai RBF giữa X1 và X2.
    def _kernel(self, X1, X2):
        return self.signal_var * np.exp(-0.5 * pairwise_sq_dists(X1, X2) / (self.length_scale ** 2))

    # Tìm mode hậu nghiệm Laplace bằng thuật toán Newton ổn định số học (Rasmussen & Williams).
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float).ravel()
        n = self.X_train_.shape[0]
        K = self._kernel(self.X_train_, self.X_train_) + 1e-6 * np.eye(n)
        f = np.zeros(n, dtype=float)
        for _ in range(self.max_iters):
            pi = sigmoid(f)
            W = pi * (1.0 - pi)
            W_sr = np.sqrt(W)
            B = np.eye(n) + (W_sr[:, None] * K) * W_sr[None, :]
            L = np.linalg.cholesky(B)
            b = W * f + (self.y_train_ - pi)
            a = b - W_sr * np.linalg.solve(L.T, np.linalg.solve(L, W_sr * (K @ b)))
            f_new = K @ a
            if np.linalg.norm(f_new - f) < self.tol:
                f = f_new
                break
            f = f_new
        self.pi_hat_ = sigmoid(f)
        self.W_sr_ = np.sqrt(self.pi_hat_ * (1.0 - self.pi_hat_))
        self.L_ = np.linalg.cholesky(np.eye(n) + (self.W_sr_[:, None] * K) * self.W_sr_[None, :])
        return self

    # Dự đoán xác suất lớp dương bằng xấp xỉ tích phân probit-Gaussian.
    def predict_proba(self, X_star):
        X_star = np.asarray(X_star, dtype=float)
        K_s = self._kernel(self.X_train_, X_star)
        f_mean = K_s.T @ (self.y_train_ - self.pi_hat_)
        v = np.linalg.solve(self.L_, self.W_sr_[:, None] * K_s)
        f_var = np.maximum(self.signal_var - np.sum(v ** 2, axis=0), 0.0)
        p1 = sigmoid(f_mean / np.sqrt(1.0 + (np.pi / 8.0) * f_var))
        return np.column_stack([1.0 - p1, p1])

    # Dự đoán nhãn nhị phân {0, 1} theo ngưỡng xác suất 0.5.
    def predict(self, X_star):
        return (self.predict_proba(X_star)[:, 1] >= 0.5).astype(int)


if __name__ == "__main__":
    X = np.linspace(-3, 3, 25)[:, None]
    y = np.sin(X[:, 0])
    gpr = GaussianProcessRegressor(length_scale=1.0, noise_var=1e-3).fit(X, y)
    mu, std = gpr.predict(X[:3], return_std=True)
    print("GPR LML:", round(gpr.log_marginal_likelihood(), 3), "std[:3]:", np.round(std, 4))
    y_cls = (X[:, 0] > 0).astype(int)
    print("GPC acc:", float(np.mean(GaussianProcessClassifier().fit(X, y_cls).predict(X) == y_cls)))
