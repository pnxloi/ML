import numpy as np

# Thuật toán phân cụm PAM (K-Medoids) sử dụng các điểm thực tế trong dữ liệu làm tâm cụm (Medoids).
class PartitioningAroundMedoids:
    # Khởi tạo số lượng cụm k và số vòng lặp tối đa.
    def __init__(self, k=3, max_iters=100):
        self.k = k
        self.max_iters = max_iters
        self.medoids = None

    # Tìm tập hợp k medoid tối thiểu hóa tổng khoảng cách từ các điểm đến medoid đại diện.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Chọn ngẫu nhiên k điểm trong X làm medoids ban đầu.
        # 2. Vòng lặp cải tiến:
        #    a. Với mỗi medoid m và mỗi điểm không phải medoid o:
        #       Thử hoán đổi m và o, tính độ thay đổi tổng chi phí khoảng cách.
        #    b. Thực hiện phép hoán đổi làm giảm chi phí nhiều nhất.
        #    c. Dừng lại khi không còn phép hoán đổi nào giảm chi phí.
        # 3. Lưu lại k medoids tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán mỗi điểm vào medoid gần nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách tới các medoids.
        # 2. Trả về chỉ số medoid gần nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    pam = PartitioningAroundMedoids(k=2)
    print('PartitioningAroundMedoids initialized successfully.')
