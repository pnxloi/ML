import numpy as np


# Kernel PCA trích xuất thành phần chính phi tuyến trong không gian RKHS thông qua tâm hóa kép ma trận Gram.
class KernelPCA:
    # Khởi tạo số chiều n_components, loại nhân ('rbf'/'poly'/'linear') và tham số gamma, degree.
    def __init__(self, n_components=2, kernel="rbf", gamma=1.0, degree=3):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.X_fit_ = None
        self.K_fit_col_mean_ = None
        self.K_fit_all_mean_ = 0.0
        self.alphas_ = None
        self.lambdas_ = None

    # Tính ma trận Gram K(X, Y) theo hàm nhân đã chọn.
    def _compute_kernel(self, X, Y):
        # Hướng dẫn:
        # 1. Cài đặt kernel 'rbf', 'poly' và 'linear' tương tự KernelMethods.
        raise NotImplementedError("Hãy tự cài đặt hàm _compute_kernel tại đây")

    # Tâm hóa kép ma trận Gram K_tilde = K - 1_N K - K 1_N + 1_N K 1_N và giải trị riêng đối xứng.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Lưu self.X_fit_ = X; tính K = _compute_kernel(X, X).
        # 2. Lưu trung bình cột K_fit_col_mean_ và trung bình tổng K_fit_all_mean_ để dùng khi transform điểm mới.
        # 3. Tính K_centered = K - row_mean - col_mean + all_mean.
        # 4. Dùng np.linalg.eigh(K_centered), sắp giảm dần trị riêng dương, lấy top-k lưu self.lambdas_ và
        #    chuẩn hóa vector riêng alphas_ = eigvecs / sqrt(lambdas_) để đảm bảo chuẩn đơn vị trong RKHS.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Chiếu dữ liệu mới X_new (Out-of-Sample Projection) bằng tâm hóa K_test theo thống kê tập huấn luyện.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Tính K_test = _compute_kernel(X, self.X_fit_).
        # 2. Tâm hóa: K_test_c = K_test - mean(K_test, axis=1, keepdims=True) - self.K_fit_col_mean_ + self.K_fit_all_mean_.
        # 3. Trả về K_test_c @ self.alphas_.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(KernelPCA())
