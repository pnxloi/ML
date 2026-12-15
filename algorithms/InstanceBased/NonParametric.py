import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import pairwise_dists


# Bộ ước lượng hồi quy hạt nhân phi tham số Nadaraya-Watson (Local Constant bậc 0).
class NadarayaWatsonRegressor(BaseEstimator, PredictorMixin):
    # Khởi tạo băng thông bandwidth, loại hạt nhân ('gaussian' hoặc 'epanechnikov') và eps.
    def __init__(self, bandwidth=1.0, kernel="gaussian", eps=1e-12):
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.eps = eps
        self.X_train_ = None
        self.y_train_ = None

    # Đánh giá trọng số hạt nhân cho khoảng cách chuẩn hóa u.
    def _kernel_weights(self, u):
        if self.kernel == "gaussian":
            return np.exp(-0.5 * u ** 2)
        if self.kernel == "epanechnikov":
            return np.maximum(0.0, 0.75 * (1.0 - u ** 2))
        raise ValueError(f"Hạt nhân không hỗ trợ: {self.kernel}")

    # Lưu dữ liệu huấn luyện.
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        if self.X_train_.ndim == 1:
            self.X_train_ = self.X_train_[:, None]
        self.y_train_ = np.asarray(y, dtype=float).ravel()
        return self

    # Dự đoán trung bình có trọng số hạt nhân cho tập dữ liệu X.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        u = pairwise_dists(X, self.X_train_) / self.bandwidth
        W = self._kernel_weights(u)
        return (W @ self.y_train_) / (np.sum(W, axis=1) + self.eps)


# Hồi quy cục bộ trọng số LOWESS / LOESS bền vững với ngoại lai bằng tái trọng số Bisquare.
class LOWESS:
    # Khởi tạo tỷ lệ láng giềng frac, bậc đa thức cục bộ và số vòng làm mịn bền vững.
    def __init__(self, frac=0.3, degree=1, n_robust_iters=2):
        self.frac = frac
        self.degree = degree
        self.n_robust_iters = n_robust_iters

    # Đánh giá hàm trọng số Tricube (1 - |u|^3)^3 trên |u| < 1.
    @staticmethod
    def _tricube(u):
        abs_u = np.abs(u)
        return np.where(abs_u < 1.0, (1.0 - abs_u ** 3) ** 3, 0.0)

    # Làm mịn chuỗi dữ liệu 1D (x, y) bằng WLS cục bộ lặp với trọng số Bisquare.
    def fit_predict(self, x, y):
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        n = x.shape[0]
        k = max(self.degree + 2, min(n, int(np.ceil(self.frac * n))))
        delta = np.ones(n, dtype=float)
        y_hat = np.zeros(n, dtype=float)

        for _ in range(1 + self.n_robust_iters):
            for i in range(n):
                dists = np.abs(x - x[i])
                nbrs = np.argpartition(dists, k - 1)[:k]
                h = float(np.max(dists[nbrs])) + 1e-12
                w = delta[nbrs] * self._tricube(dists[nbrs] / h)
                dx = x[nbrs] - x[i]
                A = np.column_stack([dx ** p for p in range(self.degree + 1)])
                Aw = A * w[:, None]
                coef, *_ = np.linalg.lstsq(Aw.T @ A + 1e-10 * np.eye(self.degree + 1), Aw.T @ y[nbrs], rcond=None)
                y_hat[i] = float(coef[0])
            resid = np.abs(y - y_hat)
            s = float(np.median(resid)) + 1e-12
            u = np.clip(resid / (6.0 * s), 0.0, 1.0)
            delta = (1.0 - u ** 2) ** 2
        return y_hat


if __name__ == "__main__":
    x = np.linspace(0, 6, 40)
    y = np.sin(x)
    nw = NadarayaWatsonRegressor(bandwidth=0.4).fit(x, y)
    print("NW MSE:", round(float(np.mean((nw.predict(x) - y) ** 2)), 4))
    print("LOWESS MSE:", round(float(np.mean((LOWESS(frac=0.35).fit_predict(x, y) - y) ** 2)), 4))
