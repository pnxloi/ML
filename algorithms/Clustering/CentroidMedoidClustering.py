import numpy as np


# Thuật toán phân cụm K-Means (Lloyd) với khởi tạo thông minh K-Means++ giảm nguy cơ cực tiểu cục bộ.
class KMeans:
    # Khởi tạo số cụm K, phương pháp khởi tạo ('kmeans++'/'random'), số vòng lặp tối đa và ngưỡng dừng.
    def __init__(self, n_clusters=3, init="kmeans++", max_iters=300, tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None

    # Khởi tạo tâm cụm theo phân phối D^2-weighting của K-Means++.
    def _init_centroids(self, X, rng):
        # Hướng dẫn:
        # 1. Chọn tâm đầu tiên ngẫu nhiên đều từ X.
        # 2. Với mỗi tâm tiếp theo 2..K: tính bình phương khoảng cách D(x)^2 tới tâm gần nhất hiện có,
        #    rút điểm kế tiếp theo xác suất D(x)^2 / sum(D(x)^2).
        raise NotImplementedError("Hãy tự cài đặt hàm _init_centroids tại đây")

    # Chạy vòng lặp Lloyd luân phiên Gán cụm (E-step cứng) và Cập nhật tâm trung bình (M-step).
    def fit(self, X):
        # Hướng dẫn:
        # 1. Gọi _init_centroids khởi tạo self.centroids_.
        # 2. Lặp tới max_iters:
        #    a. Tính khoảng cách từ mọi mẫu tới K tâm, gán labels = argmin_k ||x_i - mu_k||^2.
        #    b. Cập nhật mỗi tâm bằng trung bình các điểm trong cụm (xử lý cụm rỗng bằng điểm xa tâm nhất).
        #    c. Dừng sớm nếu ||centroids_new - centroids_old||_F < self.tol.
        # 3. Lưu self.labels_ và tổng bình phương sai số nội cụm self.inertia_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán chỉ số cụm gần nhất cho dữ liệu mới X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách từ X tới self.centroids_ và trả về chỉ số argmin.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Thuật toán K-Medoids (PAM - Partitioning Around Medoids) dùng điểm dữ liệu thực làm tâm, bền vững với ngoại lai.
class KMedoidsPAM:
    # Khởi tạo số cụm K, hàm khoảng cách ('manhattan'/'euclidean'), số vòng lặp tối đa và seed.
    def __init__(self, n_clusters=3, metric="manhattan", max_iters=100, random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iters = max_iters
        self.random_state = random_state
        self.medoid_indices_ = None
        self.medoids_ = None
        self.labels_ = None

    # Giai đoạn BUILD & SWAP: tối thiểu hóa tổng khoảng cách bất kỳ tới medoid gần nhất.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách đôi một D kích thước (N, N) theo self.metric.
        # 2. Khởi tạo tập chỉ số medoids (BUILD tham lam hoặc chọn ngẫu nhiên K chỉ số).
        # 3. Giai đoạn SWAP: lặp thử hoán đổi từng cặp (medoid m, điểm ngoài o) hoặc cập nhật medoid tối ưu trong mỗi cụm
        #    sao cho tổng chi phí sum_i min_m D[i, m] giảm nhiều nhất; dừng khi không cải thiện được nữa.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán nhãn cụm theo medoid gần nhất cho dữ liệu mới X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách từ mỗi điểm trong X tới self.medoids_ và trả về argmin.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(KMeans(), KMedoidsPAM())
