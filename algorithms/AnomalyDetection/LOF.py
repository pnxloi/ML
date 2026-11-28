import numpy as np

# Thuật toán LOF phát hiện ngoại lệ dựa trên tỷ số mật độ cục bộ có thể đạt được (Local Reachability Density).
class LocalOutlierFactor:
    # Khởi tạo số láng giềng k và tỷ lệ ngoại lệ contamination.
    def __init__(self, n_neighbors=20, contamination=0.1):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.lof_scores_ = None

    # Tính điểm LOF cho từng mẫu và gán nhãn 1 (bình thường) hoặc -1 (ngoại lệ).
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách tới láng giềng thứ k (k-distance) cho mọi điểm.
        # 2. Tính khoảng cách khả đạt: reach-dist_k(p, o) = max(k-dist(o), d(p, o)).
        # 3. Tính mật độ cục bộ khả đạt: lrd_k(p) = 1 / [trung bình reach-dist_k(p, o)].
        # 4. Tính điểm LOF: LOF_k(p) = trung bình(lrd_k(o)) / lrd_k(p).
        # 5. Xác định ngưỡng theo contamination và gán nhãn 1 hoặc -1.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    lof = LocalOutlierFactor(n_neighbors=5)
    print('LocalOutlierFactor initialized successfully.')
