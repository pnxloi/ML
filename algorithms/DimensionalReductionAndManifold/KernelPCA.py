import numpy as np

# Phân tích thành phần chính phi tuyến sử dụng Kernel Trick trong không gian đặc trưng tái tạo (RKHS).
class KernelPCA:
    # Khởi tạo số thành phần chính, loại hàm kernel và tham số gamma.
    def __init__(self, n_components=2, kernel='rbf', gamma=0.1):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.alphas_ = None
        self.lambdas_ = None

    # Xây dựng ma trận Kernel, chuẩn hóa tâm trong không gian đặc trưng và trích xuất vector riêng.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận Kernel K(X, X).
        # 2. Chuẩn hóa tâm ma trận Kernel: K_centered = K - 1_N * K - K * 1_N + 1_N * K * 1_N.
        # 3. Tìm các trị riêng và vector riêng của K_centered.
        # 4. Chuẩn hóa các vector riêng: alpha_i = v_i / sqrt(lambda_i).
        # 5. Trả về hình chiếu lên n_components vector riêng đầu tiên.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    kpca = KernelPCA(n_components=2)
    print('KernelPCA initialized successfully.')
