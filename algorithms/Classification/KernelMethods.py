import numpy as np
from algorithms.base import BaseEstimator, BaseKernel, LinearKernel, PolynomialKernel, PredictorMixin, RBFKernel


# Tạo đối tượng hàm nhân từ tên chuỗi hoặc giữ nguyên thể hiện BaseKernel được truyền vào.
def resolve_kernel(kernel, gamma=1.0, degree=3, coef0=1.0):
    if isinstance(kernel, BaseKernel):
        return kernel
    if kernel == "linear":
        return LinearKernel()
    if kernel == "poly":
        return PolynomialKernel(degree=degree, gamma=gamma, coef0=coef0)
    if kernel == "rbf":
        return RBFKernel(gamma=gamma)
    raise ValueError(f"Kernel không hỗ trợ: {kernel}")


# Hồi quy Ridge trong không gian RKHS sử dụng Định lý Representer và hàm nhân có thể thay thế.
class KernelRidgeRegression(BaseEstimator, PredictorMixin):
    # Khởi tạo hệ số điều chuẩn alpha và hàm nhân (chuỗi hoặc đối tượng BaseKernel).
    def __init__(self, alpha=1.0, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
        self.alpha = alpha
        self.kernel_fn = resolve_kernel(kernel, gamma=gamma, degree=degree, coef0=coef0)
        self.X_train_ = None
        self.dual_coef_ = None

    # Giải hệ phương trình đối ngẫu (K + alpha * I) c = y.
    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        K = self.kernel_fn(self.X_train_, self.X_train_)
        self.dual_coef_ = np.linalg.solve(K + self.alpha * np.eye(K.shape[0]), y)
        return self

    # Dự đoán giá trị hồi quy qua tổ hợp tuyến tính hạt nhân K(X, X_train) @ dual_coef_.
    def predict(self, X):
        K_test = self.kernel_fn(np.asarray(X, dtype=float), self.X_train_)
        return K_test @ self.dual_coef_


if __name__ == "__main__":
    X = np.linspace(-3, 3, 40)[:, None]
    y = np.sin(X[:, 0])
    krr = KernelRidgeRegression(alpha=0.01, kernel=RBFKernel(gamma=0.5)).fit(X, y)
    print("KRR MSE:", round(float(np.mean((krr.predict(X) - y) ** 2)), 6))
