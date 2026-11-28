import numpy as np

# Phân rã ma trận không âm NMF (V ~ W * H với W >= 0, H >= 0).
class NonNegativeMatrixFactorization:
    # Khởi tạo số lượng thành phần tiềm ẩn n_components, số vòng lặp tối đa và sai số hội tụ.
    def __init__(self, n_components=2, max_iters=200, tol=1e-4):
        self.n_components = n_components
        self.max_iters = max_iters
        self.tol = tol
        self.W = None
        self.H = None

    # Tối ưu hóa các ma trận không âm W và H bằng quy tắc cập nhật nhân (Multiplicative Updates).
    def fit_transform(self, V):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên các phần tử dương cho W (n x k) và H (k x m).
        # 2. Lặp qua các bước:
        #    a. Cập nhật H: H = H * ((W^T @ V) / (W^T @ W @ H + eps)).
        #    b. Cập nhật W: W = W * ((V @ H^T) / (W @ H @ H^T + eps)).
        #    c. Đánh giá sai số Frobenius ||V - W @ H||_F và dừng khi < tol.
        # 3. Trả về ma trận đặc trưng mới W.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    nmf = NonNegativeMatrixFactorization(n_components=2)
    print('NonNegativeMatrixFactorization initialized successfully.')
