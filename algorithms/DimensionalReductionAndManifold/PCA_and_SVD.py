import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Phân tích Thành phần Chính (PCA) tìm không gian con trực giao tối đa hóa phương sai qua SVD.
class PCA(BaseEstimator, TransformerMixin):
    # Khởi tạo số thành phần chính (số nguyên hoặc tỷ lệ phương sai trong (0, 1)).
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    # Tâm hóa X và phân rã SVD trực tiếp để trích xuất thành phần chính ổn định số học.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        self.mean_ = np.mean(X, axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = (S ** 2) / max(n - 1, 1)
        ratio = var / (np.sum(var) + 1e-15)
        if isinstance(self.n_components, float) and 0.0 < self.n_components < 1.0:
            k = int(np.searchsorted(np.cumsum(ratio), self.n_components) + 1)
        else:
            k = min(int(self.n_components), Vt.shape[0])
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    # Chiếu dữ liệu X xuống không gian k thành phần chính.
    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    # Tái tạo xấp xỉ dữ liệu từ biểu diễn thấp chiều Z về không gian gốc.
    def inverse_transform(self, Z):
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_


# Phân rã Giá trị Kỳ dị Cắt cụt (Truncated SVD) không tâm hóa dữ liệu.
class TruncatedSVD(BaseEstimator, TransformerMixin):
    # Khởi tạo số chiều giữ lại n_components.
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.singular_values_ = None
        self.components_ = None

    # Phân rã SVD của X và giữ top-k vector kỳ dị phải.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.singular_values_ = S[:k]
        self.components_ = Vt[:k]
        return self

    # Chiếu dữ liệu X lên không gian k chiều kỳ dị phải.
    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.components_.T


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 5))
    pca = PCA(n_components=2).fit(X)
    print("PCA shape:", pca.transform(X).shape, "var_ratio:", np.round(pca.explained_variance_ratio_, 3))
    print("SVD shape:", TruncatedSVD(2).fit_transform(X).shape)
