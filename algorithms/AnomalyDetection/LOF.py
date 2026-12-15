import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import pairwise_dists


# Thuật toán Local Outlier Factor (LOF) phát hiện ngoại lai cục bộ dựa trên tỷ số mật độ đạt được cục bộ.
class LocalOutlierFactor(BaseEstimator):
    # Khởi tạo số láng giềng k, tỷ lệ ngoại lai contamination và hằng số ổn định eps.
    def __init__(self, n_neighbors=10, contamination=0.1, eps=1e-12):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.eps = eps
        self.lof_scores_ = None
        self.labels_ = None

    # Tính k-distance, reachability-distance, LRD và chỉ số LOF cho mọi điểm trong X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        k = min(self.n_neighbors, n - 1)
        D = pairwise_dists(X)
        np.fill_diagonal(D, np.inf)
        order = np.argsort(D, axis=1)
        nbrs = order[:, :k]
        k_dist = D[np.arange(n), nbrs[:, -1]]

        lrd = np.zeros(n, dtype=float)
        for i in range(n):
            rd = np.maximum(k_dist[nbrs[i]], D[i, nbrs[i]])
            lrd[i] = k / (float(np.sum(rd)) + self.eps)

        self.lof_scores_ = np.array([float(np.mean(lrd[nbrs[i]])) / (lrd[i] + self.eps) for i in range(n)])
        thr = float(np.quantile(self.lof_scores_, 1.0 - self.contamination))
        self.labels_ = np.where(self.lof_scores_ > thr, -1, 1)
        return self

    # Khớp LOF trên X và trả về nhãn (+1 bình thường, -1 ngoại lai).
    def fit_predict(self, X):
        return self.fit(X).labels_


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.5, (40, 2)), [[5.0, 5.0]]])
    lof = LocalOutlierFactor(n_neighbors=8, contamination=0.05).fit(X)
    print("LOF outlier score:", round(float(lof.lof_scores_[-1]), 2), "pred:", int(lof.labels_[-1]))
