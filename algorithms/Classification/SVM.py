import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.Classification.KernelMethods import resolve_kernel


# Linear Soft-Margin SVM giải bài toán gốc (Primal) tối ưu Hinge Loss + L2 bằng Subgradient Descent.
class SupportVectorMachine(BaseEstimator, PredictorMixin):
    # Khởi tạo tốc độ học, hệ số điều chuẩn L2 và số bước lặp.
    def __init__(self, lr=0.01, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.classes_ = None
        self.w_ = None
        self.b_ = 0.0

    # Tối ưu hóa w và b bằng Subgradient Descent trên Hinge Loss.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_signed = np.where(y_idx == 1, 1.0, -1.0)
        n, d = X.shape
        self.w_ = np.zeros(d, dtype=float)
        self.b_ = 0.0
        for _ in range(self.n_iters):
            margins = y_signed * (X @ self.w_ + self.b_)
            viol = margins < 1.0
            dw = self.lambda_param * self.w_ - (X[viol].T @ y_signed[viol]) / n
            db = -float(np.sum(y_signed[viol])) / n
            self.w_ -= self.lr * dw
            self.b_ -= self.lr * db
        return self

    # Tính giá trị hàm quyết định có dấu w^T x + b.
    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_

    # Dự đoán nhãn lớp từ dấu hàm quyết định.
    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0.0).astype(int)]


# Kernel SVM giải bài toán đối ngẫu bằng thuật toán Sequential Minimal Optimization (SMO).
class SequentialMinimalOptimization(BaseEstimator, PredictorMixin):
    # Khởi tạo hệ số phạt C, hàm nhân, dung sai KKT, số pass không đổi tối đa và seed.
    def __init__(self, C=1.0, kernel="rbf", gamma=0.5, tol=1e-3, max_passes=15, random_state=None):
        self.C = C
        self.kernel_fn = resolve_kernel(kernel, gamma=gamma)
        self.tol = tol
        self.max_passes = max_passes
        self.random_state = random_state
        self.classes_ = None
        self.support_vectors_ = None
        self.support_labels_ = None
        self.support_alphas_ = None
        self.b_ = 0.0

    # Giải bài toán đối ngẫu qua vòng lặp tối ưu cặp nhân tử Lagrange (alpha_i, alpha_j).
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_s = np.where(y_idx == 1, 1.0, -1.0)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        K = self.kernel_fn(X, X)
        alphas = np.zeros(n, dtype=float)
        b = 0.0
        passes = 0

        while passes < self.max_passes:
            changed = 0
            for i in range(n):
                E_i = float((alphas * y_s) @ K[:, i] + b - y_s[i])
                if (y_s[i] * E_i < -self.tol and alphas[i] < self.C) or (y_s[i] * E_i > self.tol and alphas[i] > 0.0):
                    j = int(rng.integers(0, n - 1))
                    if j >= i:
                        j += 1
                    E_j = float((alphas * y_s) @ K[:, j] + b - y_s[j])
                    a_i_old, a_j_old = alphas[i], alphas[j]
                    if y_s[i] != y_s[j]:
                        L = max(0.0, a_j_old - a_i_old)
                        H = min(self.C, self.C + a_j_old - a_i_old)
                    else:
                        L = max(0.0, a_i_old + a_j_old - self.C)
                        H = min(self.C, a_i_old + a_j_old)
                    if L == H:
                        continue
                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0.0:
                        continue
                    alphas[j] = np.clip(a_j_old - y_s[j] * (E_i - E_j) / eta, L, H)
                    if abs(alphas[j] - a_j_old) < 1e-5:
                        continue
                    alphas[i] = a_i_old + y_s[i] * y_s[j] * (a_j_old - alphas[j])
                    b1 = b - E_i - y_s[i] * (alphas[i] - a_i_old) * K[i, i] - y_s[j] * (alphas[j] - a_j_old) * K[i, j]
                    b2 = b - E_j - y_s[i] * (alphas[i] - a_i_old) * K[i, j] - y_s[j] * (alphas[j] - a_j_old) * K[j, j]
                    if 0.0 < alphas[i] < self.C:
                        b = b1
                    elif 0.0 < alphas[j] < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)
                    changed += 1
            passes = 0 if changed > 0 else passes + 1

        sv = alphas > 1e-6
        self.support_vectors_ = X[sv]
        self.support_labels_ = y_s[sv]
        self.support_alphas_ = alphas[sv]
        self.b_ = b
        return self

    # Tính giá trị hàm quyết định đối ngẫu f(x).
    def decision_function(self, X):
        K_test = self.kernel_fn(np.asarray(X, dtype=float), self.support_vectors_)
        return K_test @ (self.support_alphas_ * self.support_labels_) + self.b_

    # Dự đoán nhãn lớp từ dấu hàm quyết định đối ngẫu.
    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0.0).astype(int)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.7, (25, 2)), rng.normal(2, 0.7, (25, 2))])
    y = np.array([0] * 25 + [1] * 25)
    print("Primal SVM acc:", float(np.mean(SupportVectorMachine().fit(X, y).predict(X) == y)))
    print("SMO SVM acc:", float(np.mean(SequentialMinimalOptimization(C=1.0, random_state=0).fit(X, y).predict(X) == y)))
