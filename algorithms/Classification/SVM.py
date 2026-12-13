import numpy as np


# Linear Soft-Margin SVM giải bài toán gốc (Primal) tối ưu hóa Hinge Loss + L2 bằng Subgradient Descent.
class SupportVectorMachine:
    # Khởi tạo tốc độ học, hệ số điều chuẩn lambda_param và số bước lặp tối ưu.
    def __init__(self, lr=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w_ = None
        self.b_ = 0.0

    # Tối ưu hóa w và b trên mục tiêu (lambda/2)||w||^2 + (1/N) sum max(0, 1 - y_i(w^T x_i + b)).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển nhãn y sang {-1, +1}; khởi tạo w = zeros(d), b = 0.0.
        # 2. Lặp qua n_iters: tính lề margin = y * (X @ w + b), tìm mặt nạ vi phạm mask = margin < 1.
        # 3. Tính subgradient: dw = lambda_param * w - (1/N) * (X[mask].T @ y[mask]), db = -(1/N) * sum(y[mask]).
        # 4. Cập nhật w -= lr * dw và b -= lr * db.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính giá trị hàm quyết định có dấu w^T x + b.
    def decision_function(self, X):
        # Hướng dẫn:
        # 1. Trả về X @ self.w_ + self.b_.
        raise NotImplementedError("Hãy tự cài đặt hàm decision_function tại đây")

    # Dự đoán nhãn lớp dựa trên dấu của hàm quyết định.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về np.where(self.decision_function(X) >= 0, 1, -1).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Kernel SVM giải bài toán đối ngẫu (Dual) bằng thuật toán Sequential Minimal Optimization (SMO).
class SequentialMinimalOptimization:
    # Khởi tạo hệ số phạt C, loại kernel, tham số gamma, dung sai KKT tol và số pass không đổi tối đa.
    def __init__(self, C=1.0, kernel="rbf", gamma=0.5, tol=1e-3, max_passes=20):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_passes = max_passes
        self.alphas_ = None
        self.b_ = 0.0
        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.support_alphas_ = None

    # Tính ma trận Gram kernel K(X, Y) (linear hoặc RBF).
    def _compute_kernel(self, X, Y):
        # Hướng dẫn:
        # 1. Nếu kernel == 'linear': trả về X @ Y.T.
        # 2. Nếu kernel == 'rbf': trả về exp(-gamma * ||x - y||^2).
        raise NotImplementedError("Hãy tự cài đặt hàm _compute_kernel tại đây")

    # Giải bài toán đối ngẫu bằng cách tối ưu cặp nhân tử Lagrange (alpha_i, alpha_j) theo điều kiện KKT.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Chuyển y về {-1, +1}; tính trước ma trận Gram K = _compute_kernel(X, X); khởi tạo alpha = 0, b = 0.
        # 2. Lặp cho tới khi passes == max_passes: chọn alpha_i vi phạm điều kiện KKT (sai số > tol).
        # 3. Chọn alpha_j (ngẫu nhiên hoặc heuristic tối đa hóa |E_i - E_j|), tính biên hộp [L, H].
        # 4. Tính eta = 2 K_ij - K_ii - K_jj (< 0), cập nhật và kẹp alpha_j trong [L, H], rồi cập nhật alpha_i và b.
        # 5. Sau hội tụ, chỉ giữ các support vectors có alpha_i > 1e-7.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính hàm quyết định đối ngẫu f(x) = sum_{i in SV} alpha_i y_i K(x_i, x) + b và phân loại.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính K_test = _compute_kernel(X, self.support_vectors_).
        # 2. Tính scores = K_test @ (self.support_alphas_ * self.support_vector_labels_) + self.b_.
        # 3. Trả về np.where(scores >= 0, 1, -1).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(SupportVectorMachine(), SequentialMinimalOptimization())
