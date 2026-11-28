import numpy as np

# Quá trình Gauss (Gaussian Process Regression) suy diễn phân phối hậu nghiệm trên không gian hàm.
class GaussianProcess:
    # Khởi tạo tham số kernel (độ dài đặc trưng, biên độ) và độ nhiễu quan sát.
    def __init__(self, kernel='rbf', length_scale=1.0, sigma_f=1.0, noise=1e-4):
        self.kernel = kernel
        self.length_scale = length_scale
        self.sigma_f = sigma_f
        self.noise = noise
        self.X_train = None
        self.y_train = None

    # Tính toán ma trận hiệp phương sai bằng hàm nhân RBF (Squared Exponential).
    def rbf_kernel(self, X1, X2):
        # Hướng dẫn:
        # 1. Tính khoảng cách bình phương pairwise: sqdist = ||X1 - X2||^2.
        # 2. Trả về sigma_f^2 * exp(-0.5 * sqdist / length_scale^2).
        raise NotImplementedError("Hãy tự cài đặt hàm rbf_kernel tại đây")

    # Lưu dữ liệu huấn luyện và tính nghịch đảo ma trận hiệp phương sai K_y^(-1).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu X và y vào self.X_train, self.y_train.
        # 2. Tính ma trận hiệp phương sai K = self.rbf_kernel(X, X) + noise^2 * I.
        # 3. Phân rã Cholesky: L = cholesky(K) để tính nghịch đảo ổn định số học.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán kỳ vọng (mu) và phương sai (sigma^2) của phân phối hậu nghiệm tại các điểm X_test.
    def predict(self, X_test):
        # Hướng dẫn:
        # 1. Tính K_s = rbf_kernel(X_train, X_test) và K_ss = rbf_kernel(X_test, X_test).
        # 2. Tính kỳ vọng: mu = K_s^T * K_y^(-1) * y_train.
        # 3. Tính phương sai: sigma2 = diag(K_ss - K_s^T * K_y^(-1) * K_s).
        # 4. Trả về mu và sigma2.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    gp = GaussianProcess()
    print('GaussianProcess initialized successfully.')
