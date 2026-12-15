import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Bộ ước lượng Hiệp phương sai Bền vững FAST-MCD giảm đơn điệu định thức det(Sigma) qua các bước C-step.
class MinimumCovarianceDeterminant(BaseEstimator):
    # Khởi tạo tỷ lệ mẫu sạch support_fraction, số lần thử khởi tạo, số C-step và tham số điều chuẩn.
    def __init__(self, support_fraction=None, n_trials=30, max_c_steps=15, reg_covar=1e-6, random_state=None):
        self.support_fraction = support_fraction
        self.n_trials = n_trials
        self.max_c_steps = max_c_steps
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.location_ = None
        self.covariance_ = None
        self.precision_ = None

    # Thực hiện một bước tập trung C-step giữ h điểm có khoảng cách Mahalanobis nhỏ nhất.
    def _c_step(self, X, mu, cov, h):
        d = X.shape[1]
        cov_reg = cov + self.reg_covar * np.eye(d)
        prec = np.linalg.inv(cov_reg)
        diff = X - mu
        d2 = np.sum((diff @ prec) * diff, axis=1)
        h_idx = np.argpartition(d2, h - 1)[:h]
        sub = X[h_idx]
        mu_new = np.mean(sub, axis=0)
        cov_new = np.cov(sub, rowvar=False) if d > 1 else np.array([[np.var(sub)]])
        _, logdet = np.linalg.slogdet(cov_new + self.reg_covar * np.eye(d))
        return mu_new, cov_new, float(logdet)

    # Tìm tập con h điểm sạch có định thức hiệp phương sai nhỏ nhất qua nhiều khởi tạo ngẫu nhiên.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        h = int(np.ceil((n + d + 1) / 2)) if self.support_fraction is None else max(d + 1, int(self.support_fraction * n))
        best_logdet = np.inf
        best_mu, best_cov = None, None

        for _ in range(self.n_trials):
            init_sub = X[rng.choice(n, size=min(d + 1, n), replace=False)]
            mu = np.mean(init_sub, axis=0)
            cov = np.cov(init_sub, rowvar=False) if d > 1 else np.array([[np.var(init_sub)]])
            prev_ld = np.inf
            for _ in range(self.max_c_steps):
                mu, cov, ld = self._c_step(X, mu, cov, h)
                if abs(prev_ld - ld) < 1e-6:
                    break
                prev_ld = ld
            if prev_ld < best_logdet:
                best_logdet, best_mu, best_cov = prev_ld, mu, cov

        self.location_ = best_mu
        self.covariance_ = best_cov + self.reg_covar * np.eye(d)
        self.precision_ = np.linalg.inv(self.covariance_)
        return self


# Mô hình Elliptic Envelope dùng ước lượng MCD để bao vùng dữ liệu bình thường bằng siêu elip Mahalanobis.
class EllipticEnvelope(BaseEstimator, PredictorMixin):
    # Khởi tạo tỷ lệ ngoại lai contamination và bộ ước lượng MCD bên trong.
    def __init__(self, contamination=0.1, support_fraction=None, random_state=None):
        self.contamination = contamination
        self.mcd = MinimumCovarianceDeterminant(support_fraction=support_fraction, random_state=random_state)
        self.threshold_ = None

    # Khớp MCD và đặt ngưỡng bình phương khoảng cách Mahalanobis theo phân vị (1 - contamination).
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mcd.fit(X)
        self.threshold_ = float(np.quantile(self.mahalanobis(X), 1.0 - self.contamination))
        return self

    # Tính bình phương khoảng cách Mahalanobis bền vững cho tập mẫu X.
    def mahalanobis(self, X):
        diff = np.asarray(X, dtype=float) - self.mcd.location_
        return np.sum((diff @ self.mcd.precision_) * diff, axis=1)

    # Trả về -1 nếu vượt ngưỡng siêu elip (ngoại lai), ngược lại +1.
    def predict(self, X):
        return np.where(self.mahalanobis(X) > self.threshold_, -1, 1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.5, (50, 2)), [[8.0, 8.0], [-7.0, 9.0]]])
    env = EllipticEnvelope(contamination=0.05, random_state=0).fit(X)
    print("EllipticEnvelope outlier preds:", env.predict(X[-2:]))
