import numpy as np


# Hồi quy Quá trình Gaussian (GPR) suy luận hậu nghiệm giải tích dùng phân rã Cholesky và Log Marginal Likelihood.
class GaussianProcessRegressor:
    # Khởi tạo tham số nhân RBF (length_scale, signal_var) và phương sai nhiễu quan sát noise_var.
    def __init__(self, length_scale=1.0, signal_var=1.0, noise_var=1e-4):
        self.length_scale = length_scale
        self.signal_var = signal_var
        self.noise_var = noise_var
        self.X_train_ = None
        self.L_ = None
        self.alpha_ = None

    # Tính ma trận hiệp phương sai RBF k(x, x') = signal_var * exp(-0.5 * ||x - x'||^2 / length_scale^2).
    def _rbf_kernel(self, X1, X2):
        # Hướng dẫn:
        # 1. Tính khoảng cách bình phương đôi một và áp dụng công thức RBF kernel.
        raise NotImplementedError("Hãy tự cài đặt hàm _rbf_kernel tại đây")

    # Phân rã Cholesky ma trận K + noise_var * I = L L^T và giải hệ tam giác tìm alpha = (K + sigma_n^2 I)^{-1} y.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu self.X_train_ = X và tính K = _rbf_kernel(X, X) + self.noise_var * np.eye(N).
        # 2. Tính phân rã Cholesky L = np.linalg.cholesky(K) (KHÔNG nghịch đảo ma trận K trực tiếp).
        # 3. Giải 2 hệ tam giác: L z = y và L^T alpha = z để lưu self.L_, self.alpha_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán phân phối hậu nghiệm Gaussian gồm kỳ vọng mu_* và phương sai (hoặc ma trận hiệp phương sai) var_*.
    def predict(self, X_star, return_std=False):
        # Hướng dẫn:
        # 1. Tính K_s = _rbf_kernel(self.X_train_, X_star) và kỳ vọng mu = K_s.T @ self.alpha_.
        # 2. Nếu return_std=True: giải L v = K_s, tính var = diag(K_ss) - sum(v**2, axis=0) (kẹp >= 0) và trả về (mu, sqrt(var)).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")

    # Tính Log Marginal Likelihood (Evidence) phục vụ tối ưu siêu tham số Type-II ML.
    def log_marginal_likelihood(self, y):
        # Hướng dẫn:
        # 1. Dùng công thức: -0.5 * (y^T alpha) - sum(log(diag(L))) - 0.5 * N * log(2 * pi).
        raise NotImplementedError("Hãy tự cài đặt hàm log_marginal_likelihood tại đây")


# Phân loại Quá trình Gaussian (GPC) nhị phân sử dụng xấp xỉ Laplace cho hậu nghiệm hàm ẩn phi-Gaussian.
class GaussianProcessClassifier:
    # Khởi tạo siêu tham số nhân RBF và số vòng lặp Newton cho xấp xỉ Laplace.
    def __init__(self, length_scale=1.0, signal_var=1.0, max_iters=50, tol=1e-6):
        self.length_scale = length_scale
        self.signal_var = signal_var
        self.max_iters = max_iters
        self.tol = tol
        self.X_train_ = None
        self.f_hat_ = None
        self.W_sr_ = None
        self.L_ = None

    # Tìm mode hậu nghiệm f_hat bằng lặp Newton-Raphson với ma trận xác định dương B = I + W^{1/2} K W^{1/2}.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo hàm ẩn f = zeros(N); tính ma trận Gram K = RBF(X, X).
        # 2. Lặp Newton: pi = sigmoid(f), W = diag(pi * (1 - pi)), phân rã Cholesky L của B = I + W^{1/2} K W^{1/2}.
        # 3. Cập nhật f theo bước Newton ổn định số học (Rasmussen & Williams Algorithm 3.1) tới khi ||df|| < tol.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán xác suất lớp dương bằng tích phân probit xấp xỉ trên kỳ vọng và phương sai hàm ẩn f_*.
    def predict_proba(self, X_star):
        # Hướng dẫn:
        # 1. Tính kỳ vọng f_bar_* = k_*^T (y - pi_hat) và phương sai v_* = k(x_*, x_*) - ||L^{-1} W^{1/2} k_*||^2.
        # 2. Xấp xỉ tích phân sigmoid-Gaussian: sigmoid(f_bar_* / sqrt(1 + (pi / 8) * v_*)).
        raise NotImplementedError("Hãy tự cài đặt hàm predict_proba tại đây")


if __name__ == "__main__":
    print(GaussianProcessRegressor(), GaussianProcessClassifier())
