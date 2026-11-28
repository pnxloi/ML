import numpy as np

# Thuật toán phân cụm dựa trên mật độ DBSCAN (Density-Based Spatial Clustering of Applications with Noise).
class DBSCAN:
    # Khởi tạo bán kính lân cận eps và số điểm tối thiểu min_samples để xác định điểm lõi.
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    # Mở rộng cụm từ các điểm lõi và gán nhãn -1 cho các điểm nhiễu (noise).
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo nhãn cho mọi điểm là chưa thăm (-1 là noise).
        # 2. Duyệt qua từng điểm trong X:
        #    a. Tìm tất cả láng giềng trong bán kính eps.
        #    b. Nếu số láng giềng >= min_samples: tạo cụm mới và mở rộng vùng mật độ (expand cluster).
        #    c. Ngược lại: tạm thời đánh dấu là nhiễu (-1).
        # 3. Trả về mảng nhãn cụm labels_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    db = DBSCAN(eps=0.3, min_samples=4)
    print('DBSCAN initialized successfully.')
