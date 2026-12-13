import numpy as np


# Thuật toán phân cụm dựa trên mật độ DBSCAN phát hiện cụm hình dạng tùy ý và điểm nhiễu (-1).
class DBSCAN:
    # Khởi tạo bán kính lân cận eps và ngưỡng số điểm tối thiểu min_samples để thành điểm lõi (Core point).
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    # Tìm tất cả chỉ số láng giềng nằm trong hình cầu bán kính self.eps quanh điểm idx.
    def _region_query(self, dist_matrix, idx):
        # Hướng dẫn:
        # 1. Trả về np.where(dist_matrix[idx] <= self.eps)[0].
        raise NotImplementedError("Hãy tự cài đặt hàm _region_query tại đây")

    # Phân loại Core / Border / Noise và mở rộng cụm liên thông mật độ bằng duyệt BFS/DFS.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách đôi một; khởi tạo labels = np.full(N, -2) (chưa thăm), nhiễu = -1.
        # 2. Với mỗi điểm chưa thăm i: tìm láng giềng N_eps(i). Nếu < min_samples -> đánh dấu tạm là nhiễu (-1).
        # 3. Nếu >= min_samples -> tạo cụm mới c, mở rộng hàng đợi qua các điểm lân cận đạt ngưỡng min_samples.
        # 4. Lưu self.labels_ và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


# Thuật toán OPTICS sắp xếp thứ tự các điểm kèm Reachability Distance để xử lý cụm có mật độ thay đổi.
class OPTICS:
    # Khởi tạo ngưỡng mật độ min_samples và bán kính tối đa max_eps.
    def __init__(self, min_samples=5, max_eps=np.inf):
        self.min_samples = min_samples
        self.max_eps = max_eps
        self.ordering_ = None
        self.reachability_ = None
        self.core_distances_ = None

    # Tính khoảng cách lõi (khoảng cách tới láng giềng thứ min_samples) và cập nhật thứ tự duyệt ưu tiên.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính core_distance[p] cho từng điểm p (np.inf nếu ít hơn min_samples điểm trong max_eps).
        # 2. Khởi tạo reachability = np.full(N, np.inf), processed = zeros(N, dtype=bool).
        # 3. Với mỗi điểm p chưa duyệt: đánh dấu processed, thêm vào ordering_; nếu là core point thì dùng hàng đợi ưu tiên
        #    cập nhật reachability[o] = min(reachability[o], max(core_dist[p], dist(p, o))) và duyệt dần theo thứ tự tăng reachability.
        # 4. Lưu self.ordering_, self.reachability_, self.core_distances_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Trích xuất nhãn cụm từ đồ thị Reachability Plot theo ngưỡng cắt eps_cut (tương đương DBSCAN ở nhiều mật độ).
    def extract_clusters(self, eps_cut):
        # Hướng dẫn:
        # 1. Duyệt các điểm theo thứ tự self.ordering_:
        #    nếu reachability[p] > eps_cut: kiểm tra core_distance[p] <= eps_cut để mở cụm mới, ngược lại gán nhiễu (-1).
        # 2. Trả về mảng nhãn cụm theo chỉ số gốc.
        raise NotImplementedError("Hãy tự cài đặt hàm extract_clusters tại đây")


if __name__ == "__main__":
    print(DBSCAN(), OPTICS())
