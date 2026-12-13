import numpy as np


# Phân tích Ma trận Không âm (NMF: V ≈ W H với W, H >= 0) dùng luật cập nhật nhân Lee-Seung (Frobenius hoặc KL).
class NonNegativeMatrixFactorization:
    # Khởi tạo số thành phần ẩn k, hàm phân kỳ ('frobenius' hoặc 'kullback-leibler'), số vòng lặp và ngưỡng hội tụ.
    def __init__(self, n_components=5, beta_loss="frobenius", max_iters=200, tol=1e-4, eps=1e-10, random_state=None):
        self.n_components = n_components
        self.beta_loss = beta_loss
        self.max_iters = max_iters
        self.tol = tol
        self.eps = eps
        self.random_state = random_state
        self.components_ = None  # Ma trận H (k, d)

    # Tìm phân tích không âm W (N, k) và H (k, d) bằng thuật toán Majorization-Minimization (Multiplicative Updates).
    def fit_transform(self, V):
        # Hướng dẫn:
        # 1. Kiểm tra V >= 0; khởi tạo dương ngẫu nhiên W (N, k) và H (k, d).
        # 2. Lặp tới max_iters:
        #    - Nếu beta_loss == 'frobenius':
        #      H *= (W.T @ V) / (W.T @ W @ H + eps); W *= (V @ H.T) / (W @ H @ H.T + eps).
        #    - Nếu beta_loss == 'kullback-leibler':
        #      ratio = V / (W @ H + eps); H *= (W.T @ ratio) / (sum(W, axis=0)[:, None] + eps);
        #      ratio = V / (W @ H + eps); W *= (ratio @ H.T) / (sum(H, axis=1)[None, :] + eps).
        # 3. Kiểm tra giảm mất mát < self.tol để dừng sớm; lưu self.components_ = H và trả về W.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")

    # Giữ cố định cơ sở H (self.components_) và giải tìm biểu diễn không âm W cho dữ liệu mới V_new.
    def transform(self, V):
        # Hướng dẫn:
        # 1. Khởi tạo dương W và chỉ lặp quy tắc cập nhật nhân cho W (giữ nguyên self.components_).
        # 2. Trả về W.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(NonNegativeMatrixFactorization())
