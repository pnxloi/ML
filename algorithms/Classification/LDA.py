import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin, TransformerMixin


# Phân tích Biệt thức Tuyến tính (LDA) dùng chung ma trận hiệp phương sai cho cả giảm chiều Fisher và phân loại.
class LinearDiscriminantAnalysis(BaseEstimator, TransformerMixin, PredictorMixin):
    # Khởi tạo số chiều chiếu n_components và hệ số co cụm shrinkage.
    def __init__(self, n_components=None, shrinkage=1e-4):
        self.n_components = n_components
        self.shrinkage = shrinkage
        self.classes_ = None
        self.priors_ = None
        self.means_ = None
        self.cov_inv_ = None
        self.scalings_ = None

    # Ước lượng S_W, S_B, ma trận hiệp phương sai chung và các trục chiếu Fisher.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, d = X.shape
        k = len(self.classes_)
        overall_mean = np.mean(X, axis=0)
        self.priors_ = np.zeros(k)
        self.means_ = np.zeros((k, d))
        S_W = np.zeros((d, d))
        S_B = np.zeros((d, d))

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.priors_[i] = X_c.shape[0] / n
            self.means_[i] = np.mean(X_c, axis=0)
            diff_w = X_c - self.means_[i]
            S_W += diff_w.T @ diff_w
            diff_b = (self.means_[i] - overall_mean)[:, None]
            S_B += X_c.shape[0] * (diff_b @ diff_b.T)

        cov = S_W / max(n - k, 1) + self.shrinkage * np.eye(d)
        self.cov_inv_ = np.linalg.inv(cov)
        eigvals, eigvecs = np.linalg.eig(self.cov_inv_ @ S_B)
        order = np.argsort(np.real(eigvals))[::-1]
        n_comp = min(k - 1, d) if self.n_components is None else min(self.n_components, k - 1, d)
        self.scalings_ = np.real(eigvecs[:, order[:n_comp]])
        return self

    # Chiếu dữ liệu X xuống không gian phân biệt Fisher.
    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.scalings_

    # Phân loại theo hàm biệt thức tuyến tính Bayes.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.zeros((X.shape[0], len(self.classes_)))
        for i in range(len(self.classes_)):
            w = self.cov_inv_ @ self.means_[i]
            b = -0.5 * float(self.means_[i] @ w) + np.log(self.priors_[i] + 1e-15)
            scores[:, i] = X @ w + b
        return self.classes_[np.argmax(scores, axis=1)]


# Phân tích Biệt thức Bậc hai (QDA) cho phép mỗi lớp có ma trận hiệp phương sai riêng.
class QuadraticDiscriminantAnalysis(BaseEstimator, PredictorMixin):
    # Khởi tạo tham số điều chuẩn hiệp phương sai reg_param.
    def __init__(self, reg_param=1e-4):
        self.reg_param = reg_param
        self.classes_ = None
        self.priors_ = None
        self.means_ = None
        self.cov_invs_ = []
        self.log_dets_ = []

    # Ước lượng tiên nghiệm, kỳ vọng và hiệp phương sai riêng của từng lớp.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, d = X.shape
        k = len(self.classes_)
        self.priors_ = np.zeros(k)
        self.means_ = np.zeros((k, d))
        self.cov_invs_ = []
        self.log_dets_ = []
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.priors_[i] = X_c.shape[0] / n
            self.means_[i] = np.mean(X_c, axis=0)
            diff = X_c - self.means_[i]
            cov = (diff.T @ diff) / max(X_c.shape[0] - 1, 1) + self.reg_param * np.eye(d)
            _, logdet = np.linalg.slogdet(cov)
            self.log_dets_.append(float(logdet))
            self.cov_invs_.append(np.linalg.inv(cov))
        return self

    # Phân loại bằng hàm biệt thức bậc hai Bayes.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.zeros((X.shape[0], len(self.classes_)))
        for i in range(len(self.classes_)):
            diff = X - self.means_[i]
            quad = np.sum((diff @ self.cov_invs_[i]) * diff, axis=1)
            scores[:, i] = -0.5 * self.log_dets_[i] - 0.5 * quad + np.log(self.priors_[i] + 1e-15)
        return self.classes_[np.argmax(scores, axis=1)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.8, (30, 3)), rng.normal(0, 0.8, (30, 3)), rng.normal(2, 0.8, (30, 3))])
    y = np.array([0] * 30 + [1] * 30 + [2] * 30)
    lda = LinearDiscriminantAnalysis().fit(X, y)
    qda = QuadraticDiscriminantAnalysis().fit(X, y)
    print("LDA acc:", float(np.mean(lda.predict(X) == y)), "proj:", lda.transform(X).shape)
    print("QDA acc:", float(np.mean(qda.predict(X) == y)))
