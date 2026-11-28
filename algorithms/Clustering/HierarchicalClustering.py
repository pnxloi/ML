import numpy as np

# Phân cụm phân cấp tích tụ (Agglomerative Hierarchical Clustering).
class HierarchicalClustering:
    # Khởi tạo số cụm đích và tiêu chí liên kết (single, complete, average, ward).
    def __init__(self, n_clusters=2, linkage='ward'):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None

    # Thực hiện gộp từng cặp cụm gần nhất cho đến khi đạt đúng n_clusters cụm.
    def fit_predict(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo mỗi điểm dữ liệu là một cụm riêng biệt.
        # 2. Tính ma trận khoảng cách pairwise ban đầu.
        # 3. Lặp lại việc tìm 2 cụm có khoảng cách nhỏ nhất theo tiêu chí linkage và gộp lại.
        # 4. Cập nhật lại ma trận khoảng cách giữa các cụm.
        # 5. Dừng lại khi số cụm còn lại bằng n_clusters.
        # 6. Gán nhãn cho từng điểm và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_predict tại đây")


if __name__ == "__main__":
    hc = HierarchicalClustering(n_clusters=3)
    print('HierarchicalClustering initialized successfully.')
