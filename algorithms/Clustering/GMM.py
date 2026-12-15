import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin, PredictorMixin
from algorithms.Clustering.CentroidMedoidClustering import KMeans
from algorithms.utils import log_sum_exp


# Mô hình Hỗn hợp Gaussian (GMM) huấn luyện bằng thuật toán EM ổn định với Log-Sum-Exp và Cholesky.
class GaussianMixtureModel(BaseEstimator, ClusterMixin, PredictorMixin):
    # Khởi tạo số thành phần K, số vòng EM tối đa, ngưỡng hội tụ, điều chuẩn hiệp phương sai và seed.
    def __init__(self, n_components=3, max_iters=200, tol=1e-4, reg_covar=1e-6, random_state=None):
        self.n_components = n_components
        self.max_iters = max_iters
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.labels_ = None

    # Tính log mật độ đa biến log N(X | mean, cov) bằng phân rã Cholesky ổn định số học.
    def _log_gaussian_pdf(self, X, mean, cov):
        d = X.shape[1]
        L = np.linalg.cholesky(cov + self.reg_covar * np.eye(d))
        log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
        diff = (X - mean).T
        z = np.linalg.solve(L, diff)
        return -0.5 * (d * np.log(2.0 * np.pi) + log_det + np.sum(z ** 2, axis=0))

    # E-step tính ma trận trách nhiệm hậu nghiệm và tổng log-likelihood.
    def _e_step(self, X):
        log_prob = np.column_stack([
            np.log(self.weights_[k] + 1e-15) + self._log_gaussian_pdf(X, self.means_[k], self.covariances_[k])
            for k in range(self.n_components)
        ])
        log_norm = log_sum_exp(log_prob, axis=1, keepdims=True)
        resp = np.exp(log_prob - log_norm)
        return resp, float(np.sum(log_norm))

    # M-step cập nhật trọng số pha trộn, kỳ vọng và ma trận hiệp phương sai điều chuẩn.
    def _m_step(self, X, resp):
        n, d = X.shape
        nk = np.sum(resp, axis=0) + 1e-10
        self.weights_ = nk / n
        self.means_ = (resp.T @ X) / nk[:, None]
        covs = np.empty((self.n_components, d, d), dtype=float)
        for k in range(self.n_components):
            diff = X - self.means_[k]
            covs[k] = ((diff * resp[:, k : k + 1]).T @ diff) / nk[k] + self.reg_covar * np.eye(d)
        self.covariances_ = covs

    # Khớp GMM bằng vòng lặp EM khởi tạo tâm từ K-Means.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        d = X.shape[1]
        km = KMeans(self.n_clusters if hasattr(self, "n_clusters") else self.n_components, random_state=self.random_state).fit(X)
        self.means_ = km.centroids_.copy()
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)
        base_cov = np.cov(X, rowvar=False) if d > 1 else np.array([[np.var(X)]])
        self.covariances_ = np.array([base_cov + self.reg_covar * np.eye(d) for _ in range(self.n_components)])

        prev_ll = -np.inf
        for _ in range(self.max_iters):
            resp, ll = self._e_step(X)
            self._m_step(X, resp)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        self.labels_ = self.predict(X)
        return self

    # Tính tiêu chí chọn mô hình BIC = -2 * log_likelihood + p * log(N).
    def bic(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        _, ll = self._e_step(X)
        p = (self.n_components - 1) + self.n_components * d + self.n_components * d * (d + 1) // 2
        return float(-2.0 * ll + p * np.log(n))

    # Dự đoán phân phối xác suất thuộc từng thành phần Gaussian.
    def predict_proba(self, X):
        resp, _ = self._e_step(np.asarray(X, dtype=float))
        return resp

    # Dự đoán nhãn cụm có xác suất hậu nghiệm lớn nhất.
    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-3, 0.6, (30, 2)), rng.normal(3, 0.6, (30, 2))])
    gmm = GaussianMixtureModel(2, random_state=0).fit(X)
    print("GMM BIC:", round(gmm.bic(X), 2), "counts:", np.bincount(gmm.labels_))
