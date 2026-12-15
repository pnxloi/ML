import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import pairwise_dists


# Thuật toán UMAP xây dựng Tập đơn hình mờ (Fuzzy Simplicial Set) và tối ưu Fuzzy Cross-Entropy bằng Negative Sampling.
class UMAP(BaseEstimator):
    # Khởi tạo số láng giềng k, min_dist, số chiều nhúng, số epoch, tốc độ học và seed.
    def __init__(self, n_neighbors=10, min_dist=0.1, n_components=2, n_epochs=120, lr=1.0, n_neg_samples=5, random_state=None):
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.n_components = n_components
        self.n_epochs = n_epochs
        self.lr = lr
        self.n_neg_samples = n_neg_samples
        self.random_state = random_state
        self.embedding_ = None

    # Xây dựng đồ thị xác suất mờ không gian cao chiều P = P_dir + P_dir^T - P_dir * P_dir^T.
    def _fuzzy_graph(self, X):
        n = X.shape[0]
        k = min(self.n_neighbors, n - 1)
        D = pairwise_dists(X)
        np.fill_diagonal(D, np.inf)
        P_dir = np.zeros((n, n), dtype=float)
        target = np.log2(max(k, 2))

        for i in range(n):
            nbrs = np.argsort(D[i])[:k]
            d_nbr = D[i, nbrs]
            rho = float(d_nbr[0])
            lo, hi, sigma = 1e-5, 100.0, 1.0
            for _ in range(30):
                val = float(np.sum(np.exp(-np.maximum(0.0, d_nbr - rho) / sigma)))
                if abs(val - target) < 1e-4:
                    break
                if val > target:
                    hi = sigma
                else:
                    lo = sigma
                sigma = 0.5 * (lo + hi)
            P_dir[i, nbrs] = np.exp(-np.maximum(0.0, d_nbr - rho) / (sigma + 1e-12))

        return P_dir + P_dir.T - P_dir * P_dir.T

    # Tối ưu tọa độ nhúng Y bằng lực hút theo cạnh mờ và lực đẩy lấy mẫu âm (Negative Sampling).
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        P = self._fuzzy_graph(X)
        a, b = 1.6, 0.9

        L = np.diag(np.sum(P, axis=1)) - P
        _, eigvecs = np.linalg.eigh(L)
        Y = eigvecs[:, 1 : self.n_components + 1].copy()
        Y = Y / (np.std(Y) + 1e-8)

        rows, cols = np.where(P > 1e-3)
        weights = P[rows, cols]

        for epoch in range(self.n_epochs):
            alpha = self.lr * (1.0 - epoch / max(self.n_epochs, 1))
            for idx in rng.permutation(rows.size):
                if rng.random() > weights[idx]:
                    continue
                i, j = rows[idx], cols[idx]
                diff = Y[i] - Y[j]
                d2 = float(np.dot(diff, diff)) + 1e-6
                grad_coef = (-2.0 * a * b * (d2 ** (b - 1.0))) / (1.0 + a * (d2 ** b))
                step = np.clip(grad_coef * diff, -4.0, 4.0)
                Y[i] += alpha * step
                Y[j] -= alpha * step

                for _ in range(self.n_neg_samples):
                    k = int(rng.integers(0, n))
                    if k == i:
                        continue
                    diff_k = Y[i] - Y[k]
                    d2_k = float(np.dot(diff_k, diff_k)) + 1e-6
                    rep_coef = (2.0 * b) / ((0.001 + d2_k) * (1.0 + a * (d2_k ** b)))
                    Y[i] += alpha * np.clip(rep_coef * diff_k, -4.0, 4.0)

        self.embedding_ = Y
        return self

    # Khớp UMAP và trả về tọa độ nhúng thấp chiều.
    def fit_transform(self, X):
        return self.fit(X).embedding_


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-3, 0.5, (15, 4)), rng.normal(3, 0.5, (15, 4))])
    print("UMAP shape:", UMAP(n_neighbors=6, n_epochs=60, random_state=0).fit_transform(X).shape)
