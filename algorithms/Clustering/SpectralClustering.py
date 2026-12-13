import numpy as np


# Thuật toán Spectral Clustering dựa trên trị riêng của Ma trận Laplacian đồ thị (RatioCut / NCut).
class SpectralClustering:
    # Khởi tạo số cụm K, kiểu đồ thị tương đồng ('rbf'/'knn'), gamma, loại Laplacian ('unnormalized'/'sym'/'rw').
    def __init__(self, n_clusters=2, affinity="rbf", gamma=1.0, n_neighbors=10, laplacian_type="sym", random_state=None):
        self.n_clusters = n_clusters
        self.affinity = affinity
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.laplacian_type = laplacian_type
        self.random_state = random_state
        self.labels_ = None

    # Xây dựng ma trận kề đối xứng W (đường chéo bằng 0) từ dữ liệu X.
    def _build_affinity(self, X):
        # Hướng dẫn:
        # 1. Nếu affinity == 'rbf': W_ij = exp(-gamma * ||x_i - x_j||^2) với W_ii = 0.
        # 2. Nếu affinity == 'knn': giữ k láng giềng gần nhất và đối xứng hóa 0.5 * (A + A.T) (hoặc max(A, A.T)).
        raise NotImplementedError("Hãy tự cài đặt hàm _build_affinity tại đây")

    # Tính ma trận Laplacian đồ thị (L = D - W, L_sym = I - D^{-1/2} W D^{-1/2}, hoặc L_rw = I - D^{-1} W).
    def _compute_laplacian(self, W):
        # Hướng dẫn:
        # 1. Tính vector bậc d = np.sum(W, axis=1) và ma trận đường chéo D (tránh chia 0 bằng eps).
        # 2. Xây dựng L theo self.laplacian_type.
        raise NotImplementedError("Hãy tự cài đặt hàm _compute_laplacian tại đây")

    # Nhúng phổ bằng K vector riêng nhỏ nhất (dùng np.linalg.eigh) rồi phân cụm bằng K-Means.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Tính W = _build_affinity(X) và L = _compute_laplacian(W).
        # 2. Lấy K vector riêng ứng với K trị riêng nhỏ nhất của L (dùng eigh cho ma trận đối xứng) tạo ma trận U (N, K).
        # 3. Nếu laplacian_type == 'sym' (thuật toán Ng-Jordan-Weiss): chuẩn hóa từng hàng của U về chuẩn L2 bằng 1.
        # 4. Chạy K-Means trên các hàng của U để gán self.labels_ và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    print(SpectralClustering())
