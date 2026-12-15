import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import pairwise_sq_dists


# Thuật toán t-SNE ánh xạ dữ liệu cao chiều xuống 2D/3D bằng cực tiểu hóa KL(P || Q) với nhân Student-t.
class TSNE(BaseEstimator):
    # Khởi tạo số chiều đích, perplexity, tốc độ học, số vòng lặp, early exaggeration và seed.
    def __init__(self, n_components=2, perplexity=15.0, lr=100.0, n_iters=300, early_exaggeration=4.0, random_state=None):
        self.n_components = n_components
        self.perplexity = perplexity
        self.lr = lr
        self.n_iters = n_iters
        self.early_exaggeration = early_exaggeration
        self.random_state = random_state
        self.embedding_ = None

    # Tìm kiếm nhị phân độ chính xác beta_i để đạt đúng Entropy log(perplexity) rồi đối xứng hóa P.
    def _joint_probabilities(self, X):
        n = X.shape[0]
        D_sq = pairwise_sq_dists(X)
        P = np.zeros((n, n), dtype=float)
        target_h = np.log(min(self.perplexity, max(n - 1, 2)))

        for i in range(n):
            beta, lo, hi = 1.0, -np.inf, np.inf
            d_i = np.delete(D_sq[i], i)
            for _ in range(40):
                p = np.exp(-d_i * beta)
                sum_p = np.sum(p) + 1e-12
                p /= sum_p
                h = -float(np.sum(p * np.log(p + 1e-12)))
                diff = h - target_h
                if abs(diff) < 1e-5:
                    break
                if diff > 0:
                    lo = beta
                    beta = beta * 2.0 if not np.isfinite(hi) else 0.5 * (beta + hi)
                else:
                    hi = beta
                    beta = beta * 0.5 if not np.isfinite(lo) else 0.5 * (beta + lo)
            row = np.insert(p, i, 0.0)
            P[i] = row

        P = (P + P.T) / (2.0 * n)
        return np.maximum(P, 1e-12)

    # Tối ưu vị trí nhúng Y bằng Gradient Descent có quán tính và giai đoạn early exaggeration.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        P = self._joint_probabilities(X)
        Y = rng.normal(0.0, 1e-4, size=(n, self.n_components))
        vel = np.zeros_like(Y)
        exag_end = min(100, self.n_iters // 3)

        for it in range(self.n_iters):
            P_eff = P * self.early_exaggeration if it < exag_end else P
            inv_dist = 1.0 / (1.0 + pairwise_sq_dists(Y))
            np.fill_diagonal(inv_dist, 0.0)
            Q = np.maximum(inv_dist / (np.sum(inv_dist) + 1e-12), 1e-12)
            pq_inv = (P_eff - Q) * inv_dist
            grad = 4.0 * (np.diag(np.sum(pq_inv, axis=1)) - pq_inv) @ Y
            mom = 0.5 if it < exag_end else 0.8
            vel = mom * vel - self.lr * grad
            Y = Y + vel
            Y -= np.mean(Y, axis=0)

        self.embedding_ = Y
        return self

    # Khớp t-SNE và trả về tọa độ nhúng thấp chiều.
    def fit_transform(self, X):
        return self.fit(X).embedding_


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-3, 0.5, (15, 4)), rng.normal(3, 0.5, (15, 4))])
    print("t-SNE shape:", TSNE(perplexity=8.0, n_iters=150, random_state=0).fit_transform(X).shape)
