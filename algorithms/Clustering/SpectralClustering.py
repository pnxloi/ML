import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin
from algorithms.Clustering.CentroidMedoidClustering import KMeans
from algorithms.utils import pairwise_sq_dists


# Thuật toán Spectral Clustering nhúng phổ bằng vector riêng nhỏ nhất của Ma trận Laplacian đồ thị rồi chạy K-Means.
class SpectralClustering(BaseEstimator, ClusterMixin):
    # Khởi tạo số cụm K, kiểu đồ thị ('rbf'/'knn'), tham số gamma, số láng giềng và loại Laplacian ('sym'/'unnormalized').
    def __init__(self, n_clusters=2, affinity="rbf", gamma=1.0, n_neighbors=10, laplacian_type="sym", random_state=None):
        self.n_clusters = n_clusters
        self.affinity = affinity
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.laplacian_type = laplacian_type
        self.random_state = random_state
        self.labels_ = None

    # Xây dựng ma trận trọng số kề đối xứng W với đường chéo bằng 0.
    def _build_affinity(self, X):
        d2 = pairwise_sq_dists(X)
        if self.affinity == "rbf":
            W = np.exp(-self.gamma * d2)
            np.fill_diagonal(W, 0.0)
            return W
        n = X.shape[0]
        k = min(self.n_neighbors, n - 1)
        np.fill_diagonal(d2, np.inf)
        nn = np.argsort(d2, axis=1)[:, :k]
        A = np.zeros((n, n), dtype=float)
        A[np.arange(n)[:, None], nn] = 1.0
        return np.maximum(A, A.T)

    # Nhúng phổ qua K vector riêng nhỏ nhất của Laplacian rồi phân cụm bằng K-Means.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        W = self._build_affinity(X)
        deg = np.sum(W, axis=1)
        if self.laplacian_type == "sym":
            d_inv_sqrt = 1.0 / np.sqrt(deg + 1e-12)
            L = np.eye(X.shape[0]) - (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
        else:
            L = np.diag(deg) - W
        _, eigvecs = np.linalg.eigh(L)
        U = eigvecs[:, : self.n_clusters]
        if self.laplacian_type == "sym":
            U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
        self.labels_ = KMeans(n_clusters=self.n_clusters, random_state=self.random_state).fit_predict(U)
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    theta = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    c1 = np.column_stack([np.cos(theta), np.sin(theta)])
    c2 = 3.0 * c1
    X = np.vstack([c1, c2])
    print("Spectral unique:", np.bincount(SpectralClustering(2, gamma=2.0, random_state=0).fit_predict(X)))
