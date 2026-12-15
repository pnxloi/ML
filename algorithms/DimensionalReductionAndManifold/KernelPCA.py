import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin
from algorithms.Classification.KernelMethods import resolve_kernel


# Kernel PCA trích xuất thành phần chính phi tuyến trong không gian RKHS bằng tâm hóa kép ma trận Gram.
class KernelPCA(BaseEstimator, TransformerMixin):
    # Khởi tạo số chiều nhúng và cấu hình hàm nhân (hỗ trợ chuỗi hoặc đối tượng BaseKernel).
    def __init__(self, n_components=2, kernel="rbf", gamma=1.0, degree=3):
        self.n_components = n_components
        self.kernel_fn = resolve_kernel(kernel, gamma=gamma, degree=degree)
        self.X_fit_ = None
        self.K_col_mean_ = None
        self.K_all_mean_ = 0.0
        self.alphas_ = None
        self.lambdas_ = None

    # Tâm hóa kép ma trận Gram K và giải trị riêng đối xứng.
    def fit(self, X, y=None):
        self.X_fit_ = np.asarray(X, dtype=float)
        K = self.kernel_fn(self.X_fit_, self.X_fit_)
        row_mean = np.mean(K, axis=1, keepdims=True)
        self.K_col_mean_ = np.mean(K, axis=0, keepdims=True)
        self.K_all_mean_ = float(np.mean(K))
        K_c = K - row_mean - self.K_col_mean_ + self.K_all_mean_
        eigvals, eigvecs = np.linalg.eigh(K_c)
        order = np.argsort(eigvals)[::-1][: self.n_components]
        self.lambdas_ = np.maximum(eigvals[order], 1e-12)
        self.alphas_ = eigvecs[:, order] / np.sqrt(self.lambdas_)
        return self

    # Chiếu dữ liệu mới X (Out-of-Sample Projection) bằng tâm hóa theo thống kê tập huấn luyện.
    def transform(self, X):
        K_test = self.kernel_fn(np.asarray(X, dtype=float), self.X_fit_)
        K_test_c = K_test - np.mean(K_test, axis=1, keepdims=True) - self.K_col_mean_ + self.K_all_mean_
        return K_test_c @ self.alphas_


if __name__ == "__main__":
    theta = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    X = np.vstack([np.column_stack([np.cos(theta), np.sin(theta)]), 3 * np.column_stack([np.cos(theta), np.sin(theta)])])
    print("KernelPCA shape:", KernelPCA(2, gamma=1.0).fit_transform(X).shape)
