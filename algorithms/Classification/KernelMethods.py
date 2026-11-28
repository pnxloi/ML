import numpy as np

# Hồi quy sườn phi tuyến áp dụng Kernel Trick (RBF / Polynomial / Linear).
class KernelRidgeRegression:
    # Khởi tạo hệ số điều chuẩn alpha, loại kernel và tham số gamma.
    def __init__(self, alpha=1.0, kernel='rbf', gamma=0.1):
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.dual_coef_ = None
        self.X_fit_ = None

    # Tính toán ma trận hạt nhân Gram K giữa hai tập dữ liệu X1 và X2.
    def compute_kernel(self, X1, X2):
        # Hướng dẫn:
        # 1. Nếu kernel == 'linear': K = X1 @ X2.T.
        # 2. Nếu kernel == 'rbf': K = exp(-gamma * ||X1 - X2||^2).
        # 3. Trả về ma trận Gram K.
        raise NotImplementedError("Hãy tự cài đặt hàm compute_kernel tại đây")

    # Tìm nghiệm đóng cho vector hệ số đối ngẫu: dual_coef = (K + alpha * I)^(-1) * y.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu X vào self.X_fit_.
        # 2. Tính ma trận Gram K = self.compute_kernel(X, X).
        # 3. Giải hệ tuyến tính (K + alpha * np.eye(n)) @ dual_coef = y.
        # 4. Lưu nghiệm vào self.dual_coef_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị đầu ra cho các mẫu mới: y_pred = K_test @ dual_coef.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận kernel giữa X và self.X_fit_.
        # 2. Trả về K_test @ self.dual_coef_.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    krr = KernelRidgeRegression(kernel='rbf')
    print('KernelRidgeRegression initialized successfully.')
