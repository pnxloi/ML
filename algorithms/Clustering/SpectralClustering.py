import numpy as np

# Thuật toán phân cụm phổ sử dụng trị riêng của ma trận Laplacian trên đồ thị tương đồng.
class SpectralClustering:
    # Khởi tạo số cụm n_clusters và hệ số gamma cho hàm tương đồng RBF.
    def __init__(self, n_clusters=2, gamma=1.0):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.labels_ = None

    # Tính Graph Laplacian, tìm các vector riêng nhỏ nhất và áp dụng K-Means trên không gian nhúng.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Xây dựng ma trận tương đồng (Affinity matrix) A: A_ij = exp(-gamma * ||x_i - x_j||^2).
        # 2. Tính ma trận bậc Degree D và ma trận Laplacian chuẩn hóa: L = D^(-1/2) * (D - A) * D^(-1/2).
        # 3. Tìm n_clusters vector riêng tương ứng với các trị riêng nhỏ nhất của L.
        # 4. Chuẩn hóa các hàng của ma trận vector riêng.
        # 5. Áp dụng K-Means trên ma trận đã chuẩn hóa để phân cụm.
        # 6. Trả về nhãn cụm.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    sc = SpectralClustering(n_clusters=2)
    print('SpectralClustering initialized successfully.')
