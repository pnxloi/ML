import numpy as np


# Phân cụm phân cấp tích tụ (Agglomerative Clustering) hỗ trợ Single, Complete, Average và Ward Linkage.
class AgglomerativeClustering:
    # Khởi tạo số cụm đích n_clusters và phương pháp liên kết ('single', 'complete', 'average', 'ward').
    def __init__(self, n_clusters=2, linkage="ward"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None
        self.linkage_matrix_ = None

    # Cập nhật khoảng cách giữa cụm mới gộp (A U B) và cụm C bằng công thức đệ quy Lance-Williams.
    def _lance_williams(self, d_ac, d_bc, d_ab, n_a, n_b, n_c):
        # Hướng dẫn:
        # 1. 'single': min(d_ac, d_bc).
        # 2. 'complete': max(d_ac, d_bc).
        # 3. 'average': (n_a * d_ac + n_b * d_bc) / (n_a + n_b).
        # 4. 'ward': sqrt(((n_a + n_c)*d_ac^2 + (n_b + n_c)*d_bc^2 - n_c*d_ab^2) / (n_a + n_b + n_c)).
        raise NotImplementedError("Hãy tự cài đặt hàm _lance_williams tại đây")

    # Hợp nhất lần lượt cặp cụm gần nhất xây dựng Dendrogram và cắt tại n_clusters cụm.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo N cụm đơn điểm và ma trận khoảng cách Euclidean đôi một (đường chéo = np.inf).
        # 2. Lặp N - 1 bước hợp nhất: tìm cặp cụm hoạt động (i, j) có khoảng cách nhỏ nhất,
        #    ghi lại (i, j, dist, size_new) vào self.linkage_matrix_ và cập nhật khoảng cách tới cụm khác bằng _lance_williams.
        # 3. Cắt cây phân cấp khi còn đúng self.n_clusters cụm để gán self.labels_ và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    print(AgglomerativeClustering())
