import numpy as np


# Thuật toán Isomap bảo toàn khoảng cách trắc địa (Geodesic Distance) trên đa tạp bằng đồ thị k-NN + Classical MDS.
class Isomap:
    # Khởi tạo số láng giềng đồ thị k và số chiều nhúng mục tiêu n_components.
    def __init__(self, n_neighbors=5, n_components=2):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.embedding_ = None

    # Tính ma trận khoảng cách ngắn nhất giữa mọi cặp đỉnh trên đồ thị k-NN (Dijkstra / Floyd-Warshall).
    def _geodesic_distances(self, X):
        # Hướng dẫn:
        # 1. Dựng đồ thị k-NN có trọng số cạnh bằng khoảng cách Euclidean (đối xứng hóa để đồ thị vô hướng).
        # 2. Chạy Dijkstra từ mỗi đỉnh (hoặc Floyd-Warshall O(N^3)) thu được ma trận khoảng cách trắc địa D_G.
        raise NotImplementedError("Hãy tự cài đặt hàm _geodesic_distances tại đây")

    # Áp dụng Classical MDS: tâm hóa kép B = -0.5 * H D_G^2 H và tách trị riêng hàng đầu.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Tính D_G = _geodesic_distances(X) và ma trận bình phương D_sq = D_G ** 2.
        # 2. Tâm hóa kép B = -0.5 * (D_sq - row_mean - col_mean + all_mean).
        # 3. Lấy top-k trị riêng dương lambda_1..k và vector riêng v_1..k bằng np.linalg.eigh(B).
        # 4. Trả về embedding Z = V_k * sqrt(lambda_k).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


# Thuật toán Locally Linear Embedding (LLE) bảo toàn trọng số tái tạo tuyến tính cục bộ của từng lân cận.
class LocallyLinearEmbedding:
    # Khởi tạo số láng giềng k, số chiều nhúng và hệ số điều chuẩn reg chống suy biến khi k > d.
    def __init__(self, n_neighbors=10, n_components=2, reg=1e-3):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.reg = reg
        self.embedding_ = None

    # Bước 1 & 2: tìm k láng giềng và giải ma trận Gram cục bộ C_i w_i = 1 tìm trọng số tái tạo W.
    def _compute_reconstruction_weights(self, X):
        # Hướng dẫn:
        # 1. Với mỗi điểm x_i, tìm k láng giềng gần nhất và lập ma trận sai lệch Z_i = X_neighbors - x_i.
        # 2. Tính ma trận Gram cục bộ C_i = Z_i @ Z_i.T; cộng reg * trace(C_i) * I (nếu k > d hoặc suy biến).
        # 3. Giải C_i w_i = 1 và chuẩn hóa w_i /= sum(w_i); điền vào ma trận trọng số W (N, N).
        raise NotImplementedError("Hãy tự cài đặt hàm _compute_reconstruction_weights tại đây")

    # Bước 3: giải bài toán trị riêng nhỏ nhất của M = (I - W)^T (I - W) bỏ qua vector riêng hằng số đầu tiên.
    def fit_transform(self, X):
        # Hướng dẫn:
        # 1. Tính W = _compute_reconstruction_weights(X) và M = (I - W).T @ (I - W).
        # 2. Dùng np.linalg.eigh(M) lấy các vector riêng từ chỉ số 1 đến n_components (bỏ trị riêng 0 ở vị trí 0).
        # 3. Lưu và trả về self.embedding_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_transform tại đây")


if __name__ == "__main__":
    print(Isomap(), LocallyLinearEmbedding())
