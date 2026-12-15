import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.Classification.KernelMethods import resolve_kernel


# Hồi quy Support Vector Regression (epsilon-SVR) tối ưu hàm mất mát không nhạy cảm trong ống epsilon.
class SupportVectorRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo độ rộng ống epsilon, hệ số phạt C, hàm nhân, tốc độ học và số vòng lặp.
    def __init__(self, epsilon=0.1, C=1.0, kernel="rbf", gamma=0.5, lr=0.01, n_iters=1000):
        self.epsilon = epsilon
        self.C = C
        self.kernel_fn = resolve_kernel(kernel, gamma=gamma)
        self.lr = lr
        self.n_iters = n_iters
        self.X_train_ = None
        self.dual_coef_ = None
        self.b_ = 0.0

    # Tối ưu hệ số biểu diễn hạt nhân bằng Subgradient Descent trên epsilon-insensitive loss + chuẩn RKHS.
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = self.X_train_.shape[0]
        K = self.kernel_fn(self.X_train_, self.X_train_)
        c = np.zeros(n, dtype=float)
        b = 0.0
        for _ in range(self.n_iters):
            preds = K @ c + b
            residual = preds - y
            subgrad = np.where(np.abs(residual) > self.epsilon, np.sign(residual), 0.0)
            dc = c / n + (self.C / n) * subgrad
            db = (self.C / n) * float(np.sum(subgrad))
            c -= self.lr * dc
            b -= self.lr * db
        self.dual_coef_ = c
        self.b_ = b
        return self

    # Dự đoán giá trị hồi quy liên tục trong không gian RKHS.
    def predict(self, X):
        K_test = self.kernel_fn(np.asarray(X, dtype=float), self.X_train_)
        return K_test @ self.dual_coef_ + self.b_


# One-Class SVM (nu-SVM) tìm siêu phẳng tách dữ liệu bình thường khỏi gốc tọa độ trong không gian RKHS.
class OneClassSVM(BaseEstimator, PredictorMixin):
    # Khởi tạo cận trên tỷ lệ ngoại lai nu in (0, 1], tham số kernel RBF gamma và số vòng lặp tối ưu.
    def __init__(self, nu=0.1, kernel="rbf", gamma=0.5, max_iters=500, tol=1e-4, random_state=None):
        self.nu = nu
        self.kernel_fn = resolve_kernel(kernel, gamma=gamma)
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.support_vectors_ = None
        self.support_alphas_ = None
        self.rho_ = 0.0

    # Giải bài toán đối ngẫu min 0.5 alpha^T K alpha với 0 <= alpha_i <= 1/(nu*N) và sum(alpha) = 1 bằng SMO.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        K = self.kernel_fn(X, X)
        upper = 1.0 / (self.nu * n)
        alpha = np.full(n, 1.0 / n, dtype=float)
        alpha = np.minimum(alpha, upper)
        alpha /= np.sum(alpha)

        for _ in range(self.max_iters):
            grad = K @ alpha
            max_diff = 0.0
            for _ in range(n):
                i, j = rng.choice(n, size=2, replace=False)
                denom = K[i, i] + K[j, j] - 2.0 * K[i, j]
                if denom <= 1e-12:
                    continue
                delta = (grad[j] - grad[i]) / denom
                a_i_new = np.clip(alpha[i] + delta, max(0.0, alpha[i] + alpha[j] - upper), min(upper, alpha[i] + alpha[j]))
                step = a_i_new - alpha[i]
                if abs(step) > 1e-8:
                    alpha[i] += step
                    alpha[j] -= step
                    grad += step * (K[:, i] - K[:, j])
                    max_diff = max(max_diff, abs(step))
            if max_diff < self.tol:
                break

        scores = K @ alpha
        free_sv = (alpha > 1e-6) & (alpha < upper - 1e-6)
        self.rho_ = float(np.median(scores[free_sv])) if np.any(free_sv) else float(np.quantile(scores, self.nu))
        sv = alpha > 1e-6
        self.support_vectors_ = X[sv]
        self.support_alphas_ = alpha[sv]
        return self

    # Tính khoảng cách có dấu tới siêu phẳng tách trong không gian RKHS.
    def decision_function(self, X):
        K_test = self.kernel_fn(np.asarray(X, dtype=float), self.support_vectors_)
        return K_test @ self.support_alphas_ - self.rho_

    # Trả về +1 cho mẫu bình thường và -1 cho ngoại lai.
    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_reg = np.linspace(-2, 2, 40)[:, None]
    y_reg = np.sin(X_reg[:, 0])
    svr = SupportVectorRegression(epsilon=0.05, C=5.0, lr=0.05, n_iters=600).fit(X_reg, y_reg)
    print("SVR MSE:", round(float(np.mean((svr.predict(X_reg) - y_reg) ** 2)), 4))
    X_in = rng.normal(0, 0.5, (50, 2))
    oc = OneClassSVM(nu=0.1, gamma=0.5, random_state=0).fit(X_in)
    print("OC-SVM inlier rate:", float(np.mean(oc.predict(X_in) == 1)), "outlier:", int(oc.predict([[5.0, 5.0]])[0]))
