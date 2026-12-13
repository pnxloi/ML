import numpy as np


# Tập hợp các hàm nhân dương xác định (Mercer Kernels: Linear, Polynomial, RBF/Gaussian).
class KernelFunction:
    # Khởi tạo loại kernel và các siêu tham số gamma, degree, coef0.
    def __init__(self, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    # Tính ma trận Gram K(X, Y) kích thước (N_X, N_Y) bằng phép toán ma trận NumPy.
    def compute(self, X, Y=None):
        # Hướng dẫn:
        # 1. Nếu Y is None: đặt Y = X.
        # 2. 'linear': X @ Y.T.
        # 3. 'poly': (self.gamma * (X @ Y.T) + self.coef0) ** self.degree.
        # 4. 'rbf': tính khoảng cách bình phương ||x||^2 + ||y||^2 - 2 x^T y (kẹp >= 0) rồi trả về exp(-gamma * dist_sq).
        raise NotImplementedError("Hãy tự cài đặt hàm compute tại đây")


# Hồi quy Ridge trong không gian RKHS (Kernel Ridge Regression) ứng dụng Định lý Representer.
class KernelRidgeRegression:
    # Khởi tạo hệ số điều chuẩn alpha và cấu hình hàm nhân KernelFunction.
    def __init__(self, alpha=1.0, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
        self.alpha = alpha
        self.kernel_fn = KernelFunction(kernel=kernel, gamma=gamma, degree=degree, coef0=coef0)
        self.X_train_ = None
        self.dual_coef_ = None

    # Giải hệ phương trình đối ngẫu (K + alpha * I) c = y bằng phân rã Cholesky/solve.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu self.X_train_ = X và tính ma trận Gram K = self.kernel_fn.compute(X, X).
        # 2. Giải hệ (K + self.alpha * np.eye(N)) @ c = y bằng np.linalg.solve.
        # 3. Lưu nghiệm đối ngẫu c vào self.dual_coef_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị đầu ra qua tổ hợp tuyến tính hạt nhân K(X_new, X_train) @ dual_coef_.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính K_test = self.kernel_fn.compute(X, self.X_train_).
        # 2. Trả về K_test @ self.dual_coef_.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(KernelFunction(), KernelRidgeRegression())
