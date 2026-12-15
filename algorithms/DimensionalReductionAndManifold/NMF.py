import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Phân tích Ma trận Không âm (NMF: V ≈ W H với W, H >= 0) dùng luật cập nhật nhân Lee-Seung.
class NonNegativeMatrixFactorization(BaseEstimator, TransformerMixin):
    # Khởi tạo số thành phần ẩn k, hàm phân kỳ ('frobenius'/'kullback-leibler'), số vòng lặp và seed.
    def __init__(self, n_components=5, beta_loss="frobenius", max_iters=200, tol=1e-4, eps=1e-10, random_state=None):
        self.n_components = n_components
        self.beta_loss = beta_loss
        self.max_iters = max_iters
        self.tol = tol
        self.eps = eps
        self.random_state = random_state
        self.components_ = None

    # Cập nhật W hoặc H theo quy tắc nhân Majorization-Minimization cho Frobenius hoặc KL.
    def _update_factor(self, V, W, H, update_H=True):
        if self.beta_loss == "frobenius":
            if update_H:
                H = H * ((W.T @ V) / (W.T @ W @ H + self.eps))
            W = W * ((V @ H.T) / (W @ H @ H.T + self.eps))
        else:
            if update_H:
                ratio = V / (W @ H + self.eps)
                H = H * ((W.T @ ratio) / (np.sum(W, axis=0)[:, None] + self.eps))
            ratio = V / (W @ H + self.eps)
            W = W * ((ratio @ H.T) / (np.sum(H, axis=1)[None, :] + self.eps))
        return W, H

    # Tìm phân tích không âm W, H trên ma trận V >= 0.
    def fit(self, V, y=None):
        V = np.asarray(V, dtype=float)
        if np.any(V < 0):
            raise ValueError("NMF yêu cầu mọi phần tử của V không âm.")
        rng = np.random.default_rng(self.random_state)
        n, d = V.shape
        W = rng.uniform(0.1, 1.0, size=(n, self.n_components))
        H = rng.uniform(0.1, 1.0, size=(self.n_components, d))
        prev_err = np.inf
        for _ in range(self.max_iters):
            W, H = self._update_factor(V, W, H, update_H=True)
            err = float(np.linalg.norm(V - W @ H))
            if abs(prev_err - err) < self.tol:
                break
            prev_err = err
        self.components_ = H
        return self

    # Giữ cố định cơ sở H (self.components_) để giải tìm biểu diễn không âm W cho V mới.
    def transform(self, V):
        V = np.asarray(V, dtype=float)
        rng = np.random.default_rng(self.random_state)
        W = rng.uniform(0.1, 1.0, size=(V.shape[0], self.n_components))
        for _ in range(self.max_iters):
            W, _ = self._update_factor(V, W, self.components_, update_H=False)
        return W


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W_true = rng.uniform(0, 2, (30, 3))
    H_true = rng.uniform(0, 2, (3, 6))
    V = W_true @ H_true
    nmf = NonNegativeMatrixFactorization(3, random_state=0).fit(V)
    W_hat = nmf.transform(V)
    print("NMF recon error:", round(float(np.linalg.norm(V - W_hat @ nmf.components_)), 4))
