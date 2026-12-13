import numpy as np


# Thuật toán Label Propagation (Zhu & Ghahramani) tìm hàm điều hòa (Harmonic Function) giữ chặt nhãn ban đầu (clamping).
class LabelPropagation:
    # Khởi tạo loại đồ thị ('rbf'/'knn'), tham số gamma, số láng giềng k, số vòng lặp và ngưỡng hội tụ.
    def __init__(self, kernel="rbf", gamma=20.0, n_neighbors=7, max_iters=1000, tol=1e-4):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.max_iters = max_iters
        self.tol = tol
        self.label_distributions_ = None
        self.transduction_ = None

    # Xây dựng ma trận chuyển xác suất theo hàng P = D^{-1} W trên toàn bộ tập X = X_L U X_U.
    def _build_transition_matrix(self, X):
        # Hướng dẫn:
        # 1. Xây ma trận trọng số W (RBF hoặc k-NN đối xứng).
        # 2. Chuẩn hóa theo hàng P = W / (np.sum(W, axis=1, keepdims=True) + 1e-12).
        raise NotImplementedError("Hãy tự cài đặt hàm _build_transition_matrix tại đây")

    # Lan truyền nhãn lặp F <- P F kèm bước kẹp cứng F_L = Y_L (hoặc giải thẳng (I - P_UU) F_U = P_UL Y_L).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Mã hóa one-hot Y cho các mẫu có nhãn (y != -1) và gán vector 0 cho mẫu chưa nhãn (y == -1).
        # 2. Lặp F_new = P @ F rồi ghi đè cứng F_new[labeled_mask] = Y[labeled_mask] cho tới khi ||F_new - F||_1 < tol.
        # 3. Chuẩn hóa hàng thành phân phối xác suất lưu vào self.label_distributions_ và suy ra self.transduction_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


# Thuật toán Label Spreading (Zhou et al.) tối ưu Tikhonov trên đồ thị với chuẩn hóa đối xứng S = D^{-1/2} W D^{-1/2}.
class LabelSpreading:
    # Khởi tạo tham số đồ thị, hệ số giữ nhãn alpha in (0, 1) (mềm hơn clamping), số vòng lặp và ngưỡng hội tụ.
    def __init__(self, kernel="rbf", gamma=20.0, n_neighbors=7, alpha=0.2, max_iters=1000, tol=1e-4):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.max_iters = max_iters
        self.tol = tol
        self.label_distributions_ = None
        self.transduction_ = None

    # Tính ma trận lan truyền đối xứng chuẩn hóa S = D^{-1/2} W D^{-1/2} (đường chéo W bằng 0).
    def _build_normalized_affinity(self, X):
        # Hướng dẫn:
        # 1. Xây ma trận W với đường chéo W_ii = 0; tính d_inv_sqrt = 1 / sqrt(sum(W, axis=1) + 1e-12).
        # 2. Trả về S = (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :].
        raise NotImplementedError("Hãy tự cài đặt hàm _build_normalized_affinity tại đây")

    # Lặp công thức mềm F^{t+1} = alpha * S F^t + (1 - alpha) * Y cho phép sửa cả nhãn nhiễu trong tập huấn luyện.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Khởi tạo ma trận nhãn Y (one-hot cho mẫu có nhãn, 0 cho mẫu chưa nhãn) và F = Y.copy().
        # 2. Lặp F_new = self.alpha * (S @ F) + (1.0 - self.alpha) * Y cho tới khi ||F_new - F||_1 < self.tol.
        # 3. Chuẩn hóa từng hàng của F để thu được self.label_distributions_ và nhãn dự đoán self.transduction_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    print(LabelPropagation(), LabelSpreading())
