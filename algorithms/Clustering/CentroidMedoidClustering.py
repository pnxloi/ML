import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin, PredictorMixin
from algorithms.utils import pairwise_sq_dists


# Thuật toán phân cụm K-Means (Lloyd) với khởi tạo K-Means++ giảm nguy cơ cực tiểu cục bộ.
class KMeans(BaseEstimator, ClusterMixin, PredictorMixin):
    # Khởi tạo số cụm K, kiểu khởi tạo ('kmeans++'/'random'), số vòng lặp và ngưỡng dừng.
    def __init__(self, n_clusters=3, init="kmeans++", max_iters=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None

    # Khởi tạo tâm cụm theo phân phối D^2-weighting của K-Means++.
    def _init_centroids(self, X, rng):
        n = X.shape[0]
        if self.init != "kmeans++":
            return X[rng.choice(n, size=self.n_clusters, replace=False)].copy()
        centers = [X[int(rng.integers(0, n))]]
        for _ in range(1, self.n_clusters):
            d2 = np.min(pairwise_sq_dists(X, np.array(centers)), axis=1)
            probs = d2 / (np.sum(d2) + 1e-15)
            centers.append(X[int(rng.choice(n, p=probs))])
        return np.array(centers, dtype=float)

    # Chạy vòng lặp Lloyd luân phiên gán cụm và cập nhật tâm trung bình.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        centroids = self._init_centroids(X, rng)
        for _ in range(self.max_iters):
            d2 = pairwise_sq_dists(X, centroids)
            labels = np.argmin(d2, axis=1)
            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                pts = X[labels == k]
                new_centroids[k] = np.mean(pts, axis=0) if pts.shape[0] > 0 else X[int(np.argmax(np.min(d2, axis=1)))]
            if np.linalg.norm(new_centroids - centroids) < self.tol:
                centroids = new_centroids
                break
            centroids = new_centroids
        self.centroids_ = centroids
        d2 = pairwise_sq_dists(X, self.centroids_)
        self.labels_ = np.argmin(d2, axis=1)
        self.inertia_ = float(np.sum(np.min(d2, axis=1)))
        return self

    # Gán nhãn cụm theo tâm gần nhất cho dữ liệu mới.
    def predict(self, X):
        return np.argmin(pairwise_sq_dists(np.asarray(X, dtype=float), self.centroids_), axis=1)


# Thuật toán phân cụm K-Medoids (PAM) dùng điểm dữ liệu thực làm tâm, bền vững với ngoại lai.
class KMedoidsPAM(BaseEstimator, ClusterMixin, PredictorMixin):
    # Khởi tạo số cụm K, hàm khoảng cách ('manhattan'/'euclidean'), số vòng lặp và seed.
    def __init__(self, n_clusters=3, metric="manhattan", max_iters=100, random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iters = max_iters
        self.random_state = random_state
        self.medoid_indices_ = None
        self.medoids_ = None
        self.labels_ = None

    # Tính ma trận khoảng cách giữa A và B theo metric đã chọn.
    def _dists(self, A, B):
        if self.metric == "manhattan":
            return np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
        return np.sqrt(pairwise_sq_dists(A, B))

    # Tối thiểu hóa tổng khoảng cách tới medoid gần nhất bằng lặp gán cụm và cập nhật medoid nội cụm.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        D = self._dists(X, X)
        medoids = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        for _ in range(self.max_iters):
            labels = np.argmin(D[:, medoids], axis=1)
            new_medoids = medoids.copy()
            for k in range(self.n_clusters):
                members = np.where(labels == k)[0]
                if members.size > 0:
                    costs = np.sum(D[np.ix_(members, members)], axis=1)
                    new_medoids[k] = members[int(np.argmin(costs))]
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids
        self.medoid_indices_ = medoids
        self.medoids_ = X[medoids]
        self.labels_ = np.argmin(D[:, medoids], axis=1)
        return self

    # Gán nhãn cụm theo medoid gần nhất.
    def predict(self, X):
        return np.argmin(self._dists(np.asarray(X, dtype=float), self.medoids_), axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-3, 0.5, (20, 2)), rng.normal(3, 0.5, (20, 2))])
    print("KMeans inertia:", round(KMeans(2, random_state=0).fit(X).inertia_, 2))
    print("PAM labels unique:", np.unique(KMedoidsPAM(2, random_state=0).fit_predict(X)))
