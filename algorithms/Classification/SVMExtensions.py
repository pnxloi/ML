import numpy as np


# Hồi quy Support Vector Regression (epsilon-SVR) với hàm mất mát không nhạy cảm trong ống epsilon.
class SupportVectorRegression:
    # Khởi tạo độ rộng ống epsilon, hệ số phạt C, tham số kernel và cấu hình tối ưu.
    def __init__(self, epsilon=0.1, C=1.0, kernel="rbf", gamma=0.5, lr=0.001, n_iters=1000):
        self.epsilon = epsilon
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.lr = lr
        self.n_iters = n_iters
        self.alpha_diff_ = None
        self.b_ = 0.0
        self.X_train_ = None

    # Huấn luyện SVR tối ưu hóa hàm mất mát max(0, |y - f(x)| - epsilon) (dạng Primal hoặc Dual).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu self.X_train_ = X và tính ma trận Gram K(X, X).
        # 2. Tối ưu cặp biến đối ngẫu (alpha, alpha*) trong [0, C] với ràng buộc sum(alpha - alpha*) = 0
        #    (bằng SMO cho SVR hoặc bài toán tối ưu bậc hai / subgradient trên biểu diễn hạt nhân).
        # 3. Lưu hiệu trọng số đối ngẫu (alpha - alpha*) vào self.alpha_diff_ và ước lượng bias b_ từ các SV tự do.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị hồi quy liên tục f(x) = sum_i (alpha_i - alpha_i*) K(x_i, x) + b.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận kernel K(X, self.X_train_) và trả về K @ self.alpha_diff_ + self.b_.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# One-Class SVM (nu-SVM) tìm siêu phẳng tách dữ liệu thường khỏi gốc tọa độ trong không gian RKHS.
class OneClassSVM:
    # Khởi tạo cận trên tỷ lệ ngoại lai nu in (0, 1], tham số kernel RBF gamma và dung sai hội tụ.
    def __init__(self, nu=0.1, gamma=0.5, tol=1e-3, max_iters=500):
        self.nu = nu
        self.gamma = gamma
        self.tol = tol
        self.max_iters = max_iters
        self.alphas_ = None
        self.rho_ = 0.0
        self.support_vectors_ = None

    # Giải bài toán đối ngẫu min 0.5 alpha^T K alpha với 0 <= alpha_i <= 1/(nu*N) và sum(alpha) = 1.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận Gram RBF K(X, X); khởi tạo alpha khả thi sao cho 0 <= alpha_i <= 1/(nu*N) và sum(alpha) = 1.
        # 2. Dùng vòng lặp SMO chọn cặp (i, j) vi phạm điều kiện KKT, cập nhật alpha_i, alpha_j giữ nguyên tổng.
        # 3. Tính ngưỡng rho_ = sum_k alpha_k K(x_k, x_s) tại một support vector nằm trong khoảng mở (0, 1/(nu*N)).
        # 4. Lưu các support vectors có alpha > 1e-7.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính điểm khoảng cách có dấu tới siêu phẳng: f(x) = sum_i alpha_i K(x_i, x) - rho.
    def decision_function(self, X):
        # Hướng dẫn:
        # 1. Tính K(X, self.support_vectors_) @ self.alphas_ - self.rho_.
        raise NotImplementedError("Hãy tự cài đặt hàm decision_function tại đây")

    # Dự đoán inlier (+1) nếu decision_function >= 0, ngược lại ngoại lai (-1).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về np.where(self.decision_function(X) >= 0, 1, -1).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(SupportVectorRegression(), OneClassSVM())
