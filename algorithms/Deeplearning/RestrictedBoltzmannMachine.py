import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import sigmoid


# Máy Boltzmann Hạn chế (RBM) huấn luyện bằng thuật toán Contrastive Divergence (CD-k).
class RestrictedBoltzmannMachine(BaseEstimator):
    # Khởi tạo số nút khả kiến, số nút ẩn, số bước Gibbs k, tốc độ học, số epoch và kích thước lô.
    def __init__(self, n_visible, n_hidden, k_gibbs=1, lr=0.05, epochs=40, batch_size=16, random_state=None):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.k_gibbs = k_gibbs
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.W = None
        self.a = None
        self.b = None

    # Rút mẫu trạng thái ẩn h từ trạng thái khả kiến v theo P(h = 1 | v).
    def sample_h(self, v, rng):
        p_h = sigmoid(v @ self.W + self.b)
        return p_h, (rng.random(p_h.shape) < p_h).astype(float)

    # Rút mẫu trạng thái khả kiến v từ trạng thái ẩn h theo P(v = 1 | h).
    def sample_v(self, h, rng):
        p_v = sigmoid(h @ self.W.T + self.a)
        return p_v, (rng.random(p_v.shape) < p_v).astype(float)

    # Tính năng lượng tự do F(v) dùng softplus ổn định số học.
    def free_energy(self, v):
        wx_b = v @ self.W + self.b
        softplus = np.log1p(np.exp(-np.abs(wx_b))) + np.maximum(wx_b, 0.0)
        return -(v @ self.a) - np.sum(softplus, axis=1)

    # Huấn luyện RBM bằng hiệu pha dương và pha âm của Contrastive Divergence CD-k.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.W = rng.normal(0.0, 0.05, size=(self.n_visible, self.n_hidden))
        self.a = np.zeros(self.n_visible, dtype=float)
        self.b = np.zeros(self.n_hidden, dtype=float)
        n = X.shape[0]

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                v0 = X[perm[start : start + self.batch_size]]
                p_h0, h_k = self.sample_h(v0, rng)
                for _ in range(self.k_gibbs):
                    p_vk, v_k = self.sample_v(h_k, rng)
                    p_hk, h_k = self.sample_h(v_k, rng)
                bs = v0.shape[0]
                self.W += self.lr * (v0.T @ p_h0 - p_vk.T @ p_hk) / bs
                self.a += self.lr * np.mean(v0 - p_vk, axis=0)
                self.b += self.lr * np.mean(p_h0 - p_hk, axis=0)
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = (rng.random((40, 6)) > 0.5).astype(float)
    rbm = RestrictedBoltzmannMachine(6, 4, epochs=30, random_state=0).fit(X)
    print("RBM mean free energy:", round(float(np.mean(rbm.free_energy(X))), 3))
