import numpy as np


# Thuật toán Local Outlier Factor (LOF) phát hiện ngoại lai cục bộ dựa trên tỷ số mật độ đạt được cục bộ (LRD).
class LocalOutlierFactor:
    # Khởi tạo số láng giềng k và tỷ lệ ngoại lai kỳ vọng contamination.
    def __init__(self, n_neighbors=20, contamination=0.1, eps=1e-12):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.eps = eps
        self.lof_scores_ = None
        self.threshold_ = None

    # Tính k-distance, reachability-distance, LRD và chỉ số LOF cho mọi điểm trong X.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách Euclidean đôi một D (đường chéo = np.inf).
        # 2. Với mỗi điểm p: tìm tập k láng giềng gần nhất N_k(p) và k_dist(p) = khoảng cách tới láng giềng thứ k.
        # 3. Tính reach_dist_k(p, o) = max(k_dist(o), D[p, o]) cho mọi o in N_k(p).
        # 4. Tính Local Reachability Density: lrd(p) = |N_k(p)| / (sum_{o in N_k(p)} reach_dist_k(p, o) + self.eps).
        # 5. Tính LOF(p) = mean_{o in N_k(p)} (lrd(o) / (lrd(p) + self.eps)) -> lưu self.lof_scores_.
        # 6. Xác định ngưỡng theo phân vị (1 - contamination) và trả về nhãn -1 (ngoại lai) hoặc +1 (bình thường).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    print(LocalOutlierFactor())
