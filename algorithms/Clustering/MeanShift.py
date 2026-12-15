import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin, PredictorMixin
from algorithms.utils import pairwise_sq_dists


# Thuật toán phân cụm Mean Shift leo đồi tìm các cực đại mật độ cục bộ không cần định trước số cụm K.
class MeanShift(BaseEstimator, ClusterMixin, PredictorMixin):
    # Khởi tạo băng thông Gaussian bandwidth, số vòng lặp tối đa và ngưỡng dừng dịch chuyển.
    def __init__(self, bandwidth=1.0, max_iters=200, tol=1e-4):
        self.bandwidth = bandwidth
        self.max_iters = max_iters
        self.tol = tol
        self.cluster_centers_ = None
        self.labels_ = None

    # Dịch chuyển từng điểm tới cực đại mật độ rồi hợp nhất các mode gần nhau thành tâm cụm.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        shifted = X.copy()
        inv_2h2 = 0.5 / (self.bandwidth ** 2)
        for _ in range(self.max_iters):
            d2 = pairwise_sq_dists(shifted, X)
            W = np.exp(-d2 * inv_2h2)
            new_shifted = (W @ X) / (np.sum(W, axis=1, keepdims=True) + 1e-12)
            if np.max(np.linalg.norm(new_shifted - shifted, axis=1)) < self.tol:
                shifted = new_shifted
                break
            shifted = new_shifted

        centers = []
        for pt in shifted:
            if not centers or min(np.linalg.norm(pt - c) for c in centers) > self.bandwidth * 0.5:
                centers.append(pt)
        self.cluster_centers_ = np.array(centers, dtype=float)
        self.labels_ = np.argmin(pairwise_sq_dists(X, self.cluster_centers_), axis=1)
        return self

    # Gán nhãn cụm cho dữ liệu mới theo tâm cực đại gần nhất.
    def predict(self, X):
        return np.argmin(pairwise_sq_dists(np.asarray(X, dtype=float), self.cluster_centers_), axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2.5, 0.4, (20, 2)), rng.normal(2.5, 0.4, (20, 2))])
    ms = MeanShift(bandwidth=1.2).fit(X)
    print("MeanShift centers:", ms.cluster_centers_.shape[0])
