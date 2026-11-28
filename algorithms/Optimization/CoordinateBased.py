import numpy as np

# Thuật toán tối ưu hóa từng tọa độ riêng lẻ (Coordinate Descent) cho hàm mất mát hồi quy Lasso/ElasticNet.
class CoordinateDescent:
    # Khởi tạo số vòng lặp tối đa và sai số hội tụ.
    def __init__(self, max_iters=1000, tol=1e-5):
        self.max_iters = max_iters
        self.tol = tol

    # Tối ưu hóa từng trọng số bằng phương pháp đóng (soft-thresholding) theo từng tọa độ.
    def optimize(self, X, y, alpha=1.0, l1_ratio=1.0):
        # Hướng dẫn:
        # 1. Khởi tạo vector trọng số w = zeros(n_features).
        # 2. Với mỗi vòng lặp:
        #    Duyệt qua từng đặc trưng j từ 0 đến n_features - 1:
        #      a. Tính phần dư từng phần: r_j = y - (X @ w - X[:, j] * w[j]).
        #      b. Tính tích vô hướng rho = X[:, j].T @ r_j.
        #      c. Cập nhật w[j] bằng toán tử Soft-Thresholding với ngưỡng phạt alpha * l1_ratio.
        #    Kiểm tra điều kiện dừng khi mức thay đổi của w nhỏ hơn tol.
        # 3. Trả về vector trọng số w.
        raise NotImplementedError("Hãy tự cài đặt hàm optimize tại đây")


if __name__ == "__main__":
    cd = CoordinateDescent()
    print('CoordinateDescent initialized successfully.')
