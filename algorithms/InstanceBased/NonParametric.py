import numpy as np


# Bộ ước lượng hồi quy hạt nhân Nadaraya-Watson (Local Constant Regression bậc 0).
class NadarayaWatsonRegressor:
    # Khởi tạo độ rộng băng thông bandwidth h và loại hạt nhân ('gaussian' hoặc 'epanechnikov').
    def __init__(self, bandwidth=1.0, kernel="gaussian", eps=1e-12):
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.eps = eps
        self.X_train_ = None
        self.y_train_ = None

    # Đánh giá trọng số hạt nhân K_h(u) với u = ||x - x_i|| / h.
    def _kernel_weights(self, u):
        # Hướng dẫn:
        # 1. 'gaussian': exp(-0.5 * u**2).
        # 2. 'epanechnikov': np.maximum(0.0, 0.75 * (1.0 - u**2)).
        raise NotImplementedError("Hãy tự cài đặt hàm _kernel_weights tại đây")

    # Lưu dữ liệu huấn luyện cho ước lượng phi tham số.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển X thành mảng 2D, y thành 1D và lưu vào self.X_train_, self.y_train_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán trung bình có trọng số hạt nhân sum_i K_h(x - x_i) y_i / sum_i K_h(x - x_i).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách chuẩn hóa u_ij = ||x_i - x_train_j||_2 / self.bandwidth.
        # 2. Tính ma trận trọng số W = _kernel_weights(U).
        # 3. Trả về (W @ self.y_train_) / (np.sum(W, axis=1) + self.eps).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Hồi quy cục bộ trọng số LOWESS / LOESS (Local Linear/Polynomial Regression) bền vững với ngoại lai.
class LOWESS:
    # Khởi tạo tỷ lệ láng giềng frac, bậc đa thức cục bộ (1=linear, 2=quadratic) và số vòng làm mịn bền vững.
    def __init__(self, frac=0.3, degree=1, n_robust_iters=2):
        self.frac = frac
        self.degree = degree
        self.n_robust_iters = n_robust_iters

    # Hàm trọng số lập phương Tricube W(u) = (1 - |u|^3)^3 với |u| < 1.
    def _tricube(self, u):
        # Hướng dẫn:
        # 1. Tính w = (1.0 - np.abs(u) ** 3) ** 3 tại |u| < 1 và 0.0 ở ngoài.
        raise NotImplementedError("Hãy tự cài đặt hàm _tricube tại đây")

    # Làm mịn dữ liệu 1D bằng WLS cục bộ kết hợp tái trọng số Bisquare theo phần dư MAD.
    def fit_predict(self, x, y):
        # Hướng dẫn:
        # 1. Xác định số điểm láng giềng k = max(degree + 2, int(np.ceil(frac * N))); khởi tạo delta = ones(N).
        # 2. Lặp 1 + self.n_robust_iters vòng:
        #    a. Với mỗi điểm x_i, tìm bán kính h_i bằng khoảng cách tới láng giềng thứ k.
        #    b. Tính trọng số kết hợp w_j = delta_j * _tricube(|x_j - x_i| / h_i).
        #    c. Giải Weighted Least Squares đa thức bậc self.degree quanh (x_j - x_i) để lấy y_hat[i].
        #    d. Cập nhật trọng số bền vững Bisquare dựa trên s = median(|y - y_hat|): delta = (1 - (e / (6s))^2)^2.
        # 3. Trả về vector dự đoán đã làm mịn y_hat.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    print(NadarayaWatsonRegressor(), LOWESS())
