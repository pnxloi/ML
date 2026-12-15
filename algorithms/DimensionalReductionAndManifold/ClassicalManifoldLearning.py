import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import pairwise_dists


# Thuật toán Isomap bảo toàn khoảng cách trắc địa trên đồ thị k-NN kết hợp Classical MDS.
class Isomap(BaseEstimator):
    # Khởi tạo số láng giềng đồ thị k và số chiều nhúng đích.
    def __init__(self, n_neighbors=5, n_components=2):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.embedding_ = None

    # Tính ma trận khoảng cách ngắn nhất giữa mọi cặp đỉnh trên đồ thị k-NN bằng Floyd-Warshall.
    def _geodesic_distances(self, X):
        n = X.shape[0]
        D = pairwise_dists(X)
        G = np.full((n, n), np.inf)
        np.fill_diagonal(G, 0.0)
        k = min(self.n_neighbors, n - 1)
        for i in range(n):
            nbrs = np.argsort(D[i])[1 : k + 1]
            G[i, nbrs] = D[i, nbrs]
        G = np.minimum(G, G.T)
        for m in range(n):
            G = np.minimum(G, G[:, m : m + 1] + G[m : m + 1, :])
        finite_max = float(np.max(G[np.isfinite(G)])) if np.any(np.isfinite(G)) else 1.0
        return np.where(np.isfinite(G), G, finite_max * 2.0)

    # Nhúng dữ liệu bằng Classical MDS trên ma trận khoảng cách trắc địa bình phương.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        D_sq = self._geodesic_distances(X) ** 2
        B = -0.5 * (D_sq - np.mean(D_sq, axis=1, keepdims=True) - np.mean(D_sq, axis=0, keepdims=True) + np.mean(D_sq))
        eigvals, eigvecs = np.linalg.eigh(B)
        order = np.argsort(eigvals)[::-1][: self.n_components]
        self.embedding_ = eigvecs[:, order] * np.sqrt(np.maximum(eigvals[order], 0.0))
        return self

    # Khớp Isomap và trả về tọa độ nhúng thấp chiều.
    def fit_transform(self, X):
        return self.fit(X).embedding_


# Thuật toán Locally Linear Embedding (LLE) bảo toàn trọng số tái tạo tuyến tính cục bộ.
class LocallyLinearEmbedding(BaseEstimator):
    # Khởi tạo số láng giềng k, số chiều nhúng và hệ số điều chuẩn chống suy biến khi k > d.
    def __init__(self, n_neighbors=8, n_components=2, reg=1e-3):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.reg = reg
        self.embedding_ = None

    # Tính trọng số tái tạo cục bộ W và giải trị riêng nhỏ nhất của M = (I - W)^T (I - W).
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        k = min(self.n_neighbors, n - 1)
        D = pairwise_dists(X)
        np.fill_diagonal(D, np.inf)
        W = np.zeros((n, n), dtype=float)

        for i in range(n):
            nbrs = np.argsort(D[i])[:k]
            Z = X[nbrs] - X[i]
            C = Z @ Z.T
            trace = float(np.trace(C))
            C += (self.reg * trace if trace > 0 else self.reg) * np.eye(k)
            w = np.linalg.solve(C, np.ones(k))
            W[i, nbrs] = w / (np.sum(w) + 1e-12)

        M = (np.eye(n) - W).T @ (np.eye(n) - W)
        _, eigvecs = np.linalg.eigh(M)
        self.embedding_ = eigvecs[:, 1 : self.n_components + 1]
        return self

    # Khớp LLE và trả về tọa độ nhúng thấp chiều.
    def fit_transform(self, X):
        return self.fit(X).embedding_


if __name__ == "__main__":
    t = np.linspace(0, 3 * np.pi, 35)
    X = np.column_stack([t * np.cos(t), t * np.sin(t), t])
    print("Isomap:", Isomap(5, 2).fit_transform(X).shape, "LLE:", LocallyLinearEmbedding(6, 2).fit_transform(X).shape)
