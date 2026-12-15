import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Lớp nền dùng chung phép tính khoảng cách Minkowski và tìm k láng giềng gần nhất cho KNN.
class _BaseKNN(BaseEstimator, PredictorMixin):
    # Khởi tạo số láng giềng k, bậc Minkowski p, kiểu trọng số và hằng số eps.
    def __init__(self, k=5, p=2, weights="uniform", eps=1e-8):
        self.k = k
        self.p = p
        self.weights = weights
        self.eps = eps
        self.X_train_ = None
        self.y_train_ = None

    # Lưu dữ liệu huấn luyện (Lazy Learning).
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        return self

    # Tìm khoảng cách và chỉ số của k láng giềng gần nhất cho từng mẫu trong X.
    def _kneighbors(self, X):
        X = np.asarray(X, dtype=float)
        diff = np.abs(X[:, None, :] - self.X_train_[None, :, :])
        dists = np.sum(diff ** self.p, axis=2) ** (1.0 / self.p)
        k = min(self.k, self.X_train_.shape[0])
        idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
        row_idx = np.arange(X.shape[0])[:, None]
        k_dists = dists[row_idx, idx]
        return k_dists, idx


# Bộ phân loại K-Nearest Neighbors hỗ trợ bầu chọn đều và bầu chọn theo trọng số khoảng cách.
class KNNClassifier(_BaseKNN):
    # Dự đoán nhãn lớp cho từng mẫu trong X dựa trên k láng giềng gần nhất.
    def predict(self, X):
        k_dists, idx = self._kneighbors(X)
        classes = np.unique(self.y_train_)
        w = np.ones_like(k_dists) if self.weights == "uniform" else 1.0 / (k_dists + self.eps)
        nbr_y = self.y_train_[idx]
        scores = np.column_stack([np.sum(w * (nbr_y == c), axis=1) for c in classes])
        return classes[np.argmax(scores, axis=1)]


# Bộ hồi quy K-Nearest Neighbors dự đoán bằng trung bình (có trọng số) của k láng giềng.
class KNNRegressor(_BaseKNN):
    # Dự đoán giá trị liên tục cho từng mẫu trong X.
    def predict(self, X):
        k_dists, idx = self._kneighbors(X)
        nbr_y = self.y_train_[idx].astype(float)
        if self.weights == "uniform":
            return np.mean(nbr_y, axis=1)
        w = 1.0 / (k_dists + self.eps)
        return np.sum(w * nbr_y, axis=1) / np.sum(w, axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-1.5, 0.5, (20, 2)), rng.normal(1.5, 0.5, (20, 2))])
    y = np.array([0] * 20 + [1] * 20)
    print("KNNClf acc:", float(np.mean(KNNClassifier(k=3, weights="distance").fit(X, y).predict(X) == y)))
    print("KNNReg MSE:", round(float(np.mean((KNNRegressor(k=3).fit(X, X[:, 0] * 2).predict(X) - X[:, 0] * 2) ** 2)), 4))
