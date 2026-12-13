import numpy as np


# Thuật toán Coordinate Descent giải bài toán hồi quy Lasso dùng toán tử Soft-Thresholding.
class CoordinateDescent:
    # Khởi tạo hệ số phạt L1 alpha, số vòng lặp tối đa và ngưỡng hội tụ.
    def __init__(self, alpha=0.1, max_iters=1000, tol=1e-5):
        self.alpha = alpha
        self.max_iters = max_iters
        self.tol = tol
        self.weights_ = None
        self.bias_ = 0.0

    # Toán tử ngưỡng mềm S(z, gamma) = sign(z) * max(|z| - gamma, 0).
    def _soft_threshold(self, z, gamma):
        # Hướng dẫn:
        # 1. Trả về np.sign(z) * np.maximum(np.abs(z) - gamma, 0.0).
        raise NotImplementedError("Hãy tự cài đặt hàm _soft_threshold tại đây")

    # Cập nhật tuần tự từng tọa độ w_j kết hợp cập nhật phần dư r trong O(N) mỗi tọa độ.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo w = zeros(d), bias = mean(y) và phần dư r = y - bias - X @ w.
        # 2. Tính trước tổng bình phương từng cột z_j = sum(X[:, j]**2).
        # 3. Lặp qua từng tọa độ j = 0..d-1:
        #    a. Cộng trả đóng góp cũ vào phần dư: r += X[:, j] * w[j].
        #    b. Tính rho_j = X[:, j]^T r và cập nhật w_new = _soft_threshold(rho_j, N * alpha) / z_j.
        #    c. Trừ đóng góp mới khỏi phần dư: r -= X[:, j] * w_new.
        # 4. Kiểm tra max|w_new - w_old| < self.tol để dừng sớm.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị đầu ra tuyến tính X @ weights_ + bias_.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về X @ self.weights_ + self.bias_.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Thuật toán Proximal Gradient Descent (ISTA / FISTA) cho hàm mục tiêu lồi tách f(w) + g(w).
class ProximalGradientDescent:
    # Khởi tạo bước học lr (<= 1/L), hệ số phạt L1, cờ tăng tốc Nesterov FISTA và số vòng lặp.
    def __init__(self, lr=0.01, l1_reg=0.1, accelerated=True, max_iters=1000, tol=1e-6):
        self.lr = lr
        self.l1_reg = l1_reg
        self.accelerated = accelerated
        self.max_iters = max_iters
        self.tol = tol

    # Toán tử gần (Proximal Operator) cho chuẩn L1: prox_{gamma * ||.||_1}(v).
    def _prox_l1(self, v, gamma):
        # Hướng dẫn:
        # 1. Áp dụng Soft-Thresholding từng phần tử: np.sign(v) * np.maximum(np.abs(v) - gamma, 0.0).
        raise NotImplementedError("Hãy tự cài đặt hàm _prox_l1 tại đây")

    # Tối ưu f(w) + l1_reg * ||w||_1 bằng ISTA hoặc FISTA với chuỗi quán tính t_{k+1}.
    def minimize(self, w_init, grad_f):
        # Hướng dẫn:
        # 1. Khởi tạo w = y = w_init.copy() và t = 1.0.
        # 2. Mỗi vòng: tính bước gradient mượt v = y - lr * grad_f(y),
        #    rồi chiếu qua toán tử gần w_next = _prox_l1(v, lr * l1_reg).
        # 3. Nếu accelerated=True (FISTA): t_next = (1 + sqrt(1 + 4*t^2)) / 2,
        #    y = w_next + ((t - 1) / t_next) * (w_next - w). Ngược lại y = w_next.
        # 4. Dừng sớm khi ||w_next - w||_2 < self.tol và trả về w_next.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


if __name__ == "__main__":
    print(CoordinateDescent(), ProximalGradientDescent())
