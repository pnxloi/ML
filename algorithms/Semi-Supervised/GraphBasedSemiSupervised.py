import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import one_hot, pairwise_sq_dists


# Xây dựng ma trận trọng số đồ thị W (RBF hoặc k-NN đối xứng) trên dữ liệu X.
def _build_graph_weights(X, kernel="rbf", gamma=10.0, n_neighbors=7, zero_diag=False):
    d2 = pairwise_sq_dists(X)
    if kernel == "rbf":
        W = np.exp(-gamma * d2)
    else:
        n = X.shape[0]
        k = min(n_neighbors, n - 1)
        np.fill_diagonal(d2, np.inf)
        nn = np.argsort(d2, axis=1)[:, :k]
        A = np.zeros((n, n), dtype=float)
        A[np.arange(n)[:, None], nn] = 1.0
        W = np.maximum(A, A.T)
    if zero_diag:
        np.fill_diagonal(W, 0.0)
    return W


# Thuật toán Label Propagation (Zhu & Ghahramani) tìm hàm điều hòa trên đồ thị có kẹp cứng nhãn đã biết.
class LabelPropagation(BaseEstimator):
    # Khởi tạo loại đồ thị ('rbf'/'knn'), tham số gamma, số láng giềng, số vòng lặp và ngưỡng hội tụ.
    def __init__(self, kernel="rbf", gamma=10.0, n_neighbors=7, max_iters=500, tol=1e-4):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.max_iters = max_iters
        self.tol = tol
        self.classes_ = None
        self.label_distributions_ = None
        self.transduction_ = None

    # Lan truyền nhãn lặp F <- P F với bước kẹp cứng F_L = Y_L.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        labeled = y != -1
        self.classes_ = np.unique(y[labeled])
        Y = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        Y[labeled] = one_hot(np.searchsorted(self.classes_, y[labeled]), len(self.classes_))

        W = _build_graph_weights(X, self.kernel, self.gamma, self.n_neighbors, zero_diag=False)
        P = W / (np.sum(W, axis=1, keepdims=True) + 1e-12)
        F = Y.copy()
        for _ in range(self.max_iters):
            F_new = P @ F
            F_new[labeled] = Y[labeled]
            if float(np.sum(np.abs(F_new - F))) < self.tol:
                F = F_new
                break
            F = F_new

        self.label_distributions_ = F / (np.sum(F, axis=1, keepdims=True) + 1e-12)
        self.transduction_ = self.classes_[np.argmax(self.label_distributions_, axis=1)]
        return self


# Thuật toán Label Spreading (Zhou et al.) tối ưu Tikhonov trên đồ thị chuẩn hóa đối xứng S = D^{-1/2} W D^{-1/2}.
class LabelSpreading(BaseEstimator):
    # Khởi tạo loại đồ thị, gamma, số láng giềng, hệ số kẹp mềm alpha in (0, 1) và ngưỡng hội tụ.
    def __init__(self, kernel="rbf", gamma=10.0, n_neighbors=7, alpha=0.8, max_iters=500, tol=1e-4):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.max_iters = max_iters
        self.tol = tol
        self.classes_ = None
        self.label_distributions_ = None
        self.transduction_ = None

    # Lặp công thức lan truyền mềm F^{t+1} = alpha * S F^t + (1 - alpha) * Y.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        labeled = y != -1
        self.classes_ = np.unique(y[labeled])
        Y = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        Y[labeled] = one_hot(np.searchsorted(self.classes_, y[labeled]), len(self.classes_))

        W = _build_graph_weights(X, self.kernel, self.gamma, self.n_neighbors, zero_diag=True)
        d_inv_sqrt = 1.0 / np.sqrt(np.sum(W, axis=1) + 1e-12)
        S = (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
        F = Y.copy()
        for _ in range(self.max_iters):
            F_new = self.alpha * (S @ F) + (1.0 - self.alpha) * Y
            if float(np.sum(np.abs(F_new - F))) < self.tol:
                F = F_new
                break
            F = F_new

        self.label_distributions_ = F / (np.sum(F, axis=1, keepdims=True) + 1e-12)
        self.transduction_ = self.classes_[np.argmax(self.label_distributions_, axis=1)]
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.4, (20, 2)), rng.normal(2, 0.4, (20, 2))])
    y_true = np.array([0] * 20 + [1] * 20)
    y_semi = np.full(40, -1)
    y_semi[[0, 20]] = [0, 1]
    print("LP acc:", float(np.mean(LabelPropagation(gamma=1.0).fit(X, y_semi).transduction_ == y_true)))
    print("LS acc:", float(np.mean(LabelSpreading(gamma=1.0).fit(X, y_semi).transduction_ == y_true)))
