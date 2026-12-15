import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import sigmoid


# Mô hình Tuyến tính Tổng quát (GLM) hỗ trợ họ phân phối Gaussian, Bernoulli, Poisson và Gamma.
class GeneralizedLinearModel(BaseEstimator, PredictorMixin):
    # Khởi tạo họ phân phối ('gaussian', 'bernoulli', 'poisson', 'gamma'), tốc độ học và số vòng lặp.
    def __init__(self, family="gaussian", learning_rate=0.01, n_iters=1000):
        self.family = family
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.weights_ = None
        self.bias_ = 0.0

    # Ánh xạ bộ dự đoán tuyến tính eta sang kỳ vọng mu qua hàm ngược liên kết.
    def _inverse_link(self, eta):
        if self.family == "gaussian":
            return eta
        if self.family == "bernoulli":
            return sigmoid(eta)
        if self.family in ("poisson", "gamma"):
            return np.exp(np.clip(eta, -50.0, 50.0))
        raise ValueError(f"Họ phân phối không hỗ trợ: {self.family}")

    # Tính phần dư chuẩn hóa theo đạo hàm Deviance cho từng họ phân phối.
    def _residual(self, mu, y):
        if self.family == "gamma":
            return (mu - y) / np.maximum(mu, 1e-8)
        return mu - y

    # Ước lượng tham số cực đại hợp lý (MLE) bằng Gradient Descent trên Deviance.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self.family == "gamma":
            y = np.maximum(y, 1e-8)
        n, d = X.shape
        self.weights_ = np.zeros(d, dtype=float)
        self.bias_ = 0.0
        for _ in range(self.n_iters):
            mu = self._inverse_link(X @ self.weights_ + self.bias_)
            err = self._residual(mu, y)
            self.weights_ -= self.learning_rate * (X.T @ err) / n
            self.bias_ -= self.learning_rate * float(np.mean(err))
        return self

    # Dự đoán giá trị kỳ vọng mu = g^{-1}(X @ weights_ + bias_).
    def predict(self, X):
        return self._inverse_link(np.asarray(X, dtype=float) @ self.weights_ + self.bias_)


# Hồi quy Poisson cho dữ liệu đếm không âm sử dụng hàm liên kết log.
class PoissonRegression(GeneralizedLinearModel):
    # Khởi tạo GLM với họ phân phối Poisson.
    def __init__(self, learning_rate=0.01, n_iters=1000):
        super().__init__(family="poisson", learning_rate=learning_rate, n_iters=n_iters)


# Hồi quy Gamma cho dữ liệu dương lệch phải sử dụng hàm liên kết log.
class GammaRegression(GeneralizedLinearModel):
    # Khởi tạo GLM với họ phân phối Gamma.
    def __init__(self, learning_rate=0.005, n_iters=1000):
        super().__init__(family="gamma", learning_rate=learning_rate, n_iters=n_iters)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(80, 2))
    y_pois = rng.poisson(np.exp(0.5 + 1.0 * X[:, 0] - 0.5 * X[:, 1]))
    y_gam = rng.gamma(shape=5.0, scale=np.exp(0.3 + 0.8 * X[:, 0]) / 5.0)
    print("Poisson pred[:3]:", np.round(PoissonRegression(0.05, 1500).fit(X, y_pois).predict(X[:3]), 2))
    print("Gamma pred[:3]:", np.round(GammaRegression(0.05, 1500).fit(X, y_gam).predict(X[:3]), 2))
