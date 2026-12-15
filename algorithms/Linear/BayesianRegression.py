import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import add_bias


# Hồi quy Tuyến tính Bayes với tiên nghiệm Gaussian liên hợp suy ra toàn bộ phân phối hậu nghiệm và độ bất định dự đoán.
class BayesianLinearRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo độ chính xác tiên nghiệm alpha và độ chính xác nhiễu quan sát beta.
    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha = alpha
        self.beta = beta
        self.w_mean_ = None
        self.w_cov_ = None

    # Tính kỳ vọng hậu nghiệm w_mean_ và ma trận hiệp phương sai hậu nghiệm w_cov_ bằng giải hệ tuyến tính ổn định.
    def fit(self, X, y):
        X_b = add_bias(X)
        y = np.asarray(y, dtype=float).ravel()
        precision = self.alpha * np.eye(X_b.shape[1]) + self.beta * (X_b.T @ X_b)
        self.w_cov_ = np.linalg.inv(precision)
        self.w_mean_ = self.beta * (self.w_cov_ @ (X_b.T @ y))
        return self

    # Dự đoán kỳ vọng (và độ lệch chuẩn phân phối dự đoán hậu nghiệm nếu return_std=True).
    def predict(self, X, return_std=False):
        X_b = add_bias(X)
        mean = X_b @ self.w_mean_
        if not return_std:
            return mean
        var = (1.0 / self.beta) + np.sum((X_b @ self.w_cov_) * X_b, axis=1)
        return mean, np.sqrt(np.maximum(var, 0.0))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 2, size=(50, 2))
    y = 1.0 + 3.0 * X[:, 0] - 2.0 * X[:, 1] + 0.2 * rng.normal(size=50)
    model = BayesianLinearRegression(alpha=0.1, beta=25.0).fit(X, y)
    mean, std = model.predict(X[:3], return_std=True)
    print("Posterior mean weights:", np.round(model.w_mean_, 3), "Pred std:", np.round(std, 4))
