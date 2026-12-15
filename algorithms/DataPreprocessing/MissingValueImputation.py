import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Điền giá trị khuyết đơn biến theo từng cột bằng mean, median hoặc mode.
class UnivariateImputer(BaseEstimator, TransformerMixin):
    # Khởi tạo chiến lược điền khuyết.
    def __init__(self, strategy="mean"):
        self.strategy = strategy
        self.statistics_ = None

    # Tính giá trị đại diện hợp lệ cho từng cột trên tập dữ liệu X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        stats = np.zeros(X.shape[1], dtype=float)
        for j in range(X.shape[1]):
            col = X[~np.isnan(X[:, j]), j]
            if col.size == 0:
                stats[j] = 0.0
            elif self.strategy == "mean":
                stats[j] = np.mean(col)
            elif self.strategy == "median":
                stats[j] = np.median(col)
            elif self.strategy == "mode":
                vals, counts = np.unique(col, return_counts=True)
                stats[j] = vals[np.argmax(counts)]
            else:
                raise ValueError(f"Chiến lược không hợp lệ: {self.strategy}")
        self.statistics_ = stats
        return self

    # Thay thế toàn bộ phần tử NaN bằng thống kê đã học.
    def transform(self, X):
        X_out = np.array(X, dtype=float, copy=True)
        rows, cols = np.where(np.isnan(X_out))
        X_out[rows, cols] = self.statistics_[cols]
        return X_out


# Điền giá trị khuyết đa biến dựa trên K láng giềng gần nhất với khoảng cách nan-Euclidean.
class KNNImputer(BaseEstimator, TransformerMixin):
    # Khởi tạo số láng giềng và kiểu trọng số ('uniform' hoặc 'distance').
    def __init__(self, n_neighbors=5, weights="uniform", eps=1e-8):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.eps = eps
        self.X_fit_ = None
        self.col_means_ = None

    # Lưu dữ liệu tham chiếu và trung bình cột dự phòng.
    def fit(self, X, y=None):
        self.X_fit_ = np.asarray(X, dtype=float)
        self.col_means_ = np.nanmean(self.X_fit_, axis=0)
        self.col_means_ = np.where(np.isnan(self.col_means_), 0.0, self.col_means_)
        return self

    # Tính khoảng cách nan-Euclidean giữa một mẫu x và toàn bộ tập tham chiếu.
    def _nan_euclidean_distances(self, x):
        valid = (~np.isnan(self.X_fit_)) & (~np.isnan(x))
        counts = np.sum(valid, axis=1)
        diff = np.where(valid, self.X_fit_ - x, 0.0)
        sq = np.sum(diff ** 2, axis=1)
        d = x.shape[0]
        dists = np.full(self.X_fit_.shape[0], np.inf)
        ok = counts > 0
        dists[ok] = np.sqrt((d / counts[ok]) * sq[ok])
        return dists

    # Điền các ô NaN trong X bằng trung bình (có trọng số) của k láng giềng gần nhất.
    def transform(self, X):
        X_out = np.array(X, dtype=float, copy=True)
        for i in range(X_out.shape[0]):
            miss_cols = np.where(np.isnan(X_out[i]))[0]
            if miss_cols.size == 0:
                continue
            dists = self._nan_euclidean_distances(X_out[i])
            order = np.argsort(dists)
            for j in miss_cols:
                valid_idx = [idx for idx in order if not np.isnan(self.X_fit_[idx, j]) and np.isfinite(dists[idx])]
                neighbors = valid_idx[: self.n_neighbors]
                if not neighbors:
                    X_out[i, j] = self.col_means_[j]
                    continue
                vals = self.X_fit_[neighbors, j]
                if self.weights == "distance":
                    w = 1.0 / (dists[neighbors] + self.eps)
                    X_out[i, j] = np.sum(w * vals) / np.sum(w)
                else:
                    X_out[i, j] = np.mean(vals)
        return X_out


# Điền khuyết lặp đa biến theo phương trình chuỗi (MICE) dùng hồi quy Ridge nội bộ.
class MICEImputer(BaseEstimator, TransformerMixin):
    # Khởi tạo số vòng lặp tối đa, ngưỡng hội tụ và hệ số điều chuẩn Ridge.
    def __init__(self, max_iter=10, tol=1e-3, ridge_alpha=1e-2):
        self.max_iter = max_iter
        self.tol = tol
        self.ridge_alpha = ridge_alpha
        self.init_imputer_ = UnivariateImputer(strategy="mean")
        self.models_ = {}

    # Giải hồi quy Ridge với hệ số chặn để dự đoán một cột theo các cột còn lại.
    def _fit_ridge(self, X_sub, y_sub):
        n, d = X_sub.shape
        X_b = np.hstack([np.ones((n, 1)), X_sub])
        reg = self.ridge_alpha * np.eye(d + 1)
        reg[0, 0] = 0.0
        return np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y_sub)

    # Học các mô hình hồi quy từng cột theo cơ chế lặp round-robin trên X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        missing_mask = np.isnan(X)
        X_imp = self.init_imputer_.fit_transform(X)
        n_features = X.shape[1]
        cols_with_na = [j for j in range(n_features) if np.any(missing_mask[:, j])]
        for _ in range(self.max_iter):
            prev = X_imp.copy()
            for j in cols_with_na:
                obs = ~missing_mask[:, j]
                if np.sum(obs) < 2:
                    continue
                other = [c for c in range(n_features) if c != j]
                w = self._fit_ridge(X_imp[obs][:, other], X_imp[obs, j])
                self.models_[j] = (other, w)
                miss = missing_mask[:, j]
                X_b = np.hstack([np.ones((np.sum(miss), 1)), X_imp[miss][:, other]])
                X_imp[miss, j] = X_b @ w
            if np.max(np.abs(X_imp - prev)) < self.tol:
                break
        return self

    # Áp dụng chuỗi mô hình hồi quy đã học để điền khuyết trên X.
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        missing_mask = np.isnan(X)
        X_imp = self.init_imputer_.transform(X)
        for _ in range(self.max_iter):
            prev = X_imp.copy()
            for j, (other, w) in self.models_.items():
                miss = missing_mask[:, j]
                if np.any(miss):
                    X_b = np.hstack([np.ones((np.sum(miss), 1)), X_imp[miss][:, other]])
                    X_imp[miss, j] = X_b @ w
            if np.max(np.abs(X_imp - prev)) < self.tol:
                break
        return X_imp


if __name__ == "__main__":
    X = np.array([[1.0, 2.0], [np.nan, 4.0], [3.0, 6.0], [4.0, np.nan]])
    print("Univariate:", UnivariateImputer().fit_transform(X))
    print("KNN:", KNNImputer(n_neighbors=2).fit_transform(X))
    print("MICE:", MICEImputer().fit_transform(X))
