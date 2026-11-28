import numpy as np

# Thuật toán phân cụm K-Means dựa trên khoảng cách Euclid và cập nhật trọng tâm cụm.
class KMeans:
    # Khởi tạo số cụm k, số vòng lặp tối đa và ngưỡng hội tụ thay đổi tâm cụm.
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None

    # Tìm k tâm cụm tối ưu hóa tiêu chí Within-Cluster Sum of Squares (WCSS).
    def fit(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên k tâm cụm từ các điểm trong X (K-Means++ hoặc random).
        # 2. Lặp qua max_iters lần:
        #    a. Bước gán (Assignment): gán mỗi điểm vào tâm cụm gần nhất.
        #    b. Bước cập nhật (Update): tính lại tâm cụm bằng trung bình tọa độ các điểm trong cụm.
        #    c. Kiểm tra nếu độ dịch chuyển tâm < tol thì dừng sớm.
        # 3. Lưu centroids vào self.centroids.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán nhãn cụm cho các điểm dữ liệu mới.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách từ mỗi điểm trong X đến các tâm cụm self.centroids.
        # 2. Trả về chỉ số tâm cụm gần nhất (argmin).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    km = KMeans(k=3)
    print('KMeans initialized successfully.')
