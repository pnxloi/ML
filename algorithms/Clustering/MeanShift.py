import numpy as np


# Thuật toán phân cụm tìm cực đại mật độ phi tham số Mean Shift (không cần định trước số cụm K).
class MeanShift:
    # Khởi tạo băng thông bandwidth h, ngưỡng hội tụ dịch chuyển tol và số vòng lặp tối đa.
    def __init__(self, bandwidth=1.0, max_iters=300, tol=1e-4):
        self.bandwidth = bandwidth
        self.max_iters = max_iters
        self.tol = tol
        self.cluster_centers_ = None
        self.labels_ = None

    # Tính một bước dịch chuyển điểm m(x) tới trung bình trọng số hạt nhân Gaussian trong lân cận.
    def _shift_point(self, x, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách bình phương dist_sq = sum((X - x)^2, axis=1).
        # 2. Tính trọng số Gaussian w = exp(-0.5 * dist_sq / (self.bandwidth ** 2)).
        # 3. Trả về (w @ X) / (np.sum(w) + 1e-12).
        raise NotImplementedError("Hãy tự cài đặt hàm _shift_point tại đây")

    # Đẩy mọi điểm hạt giống leo đồi tới các cực đại địa phương (modes), gộp các mode gần nhau và gán cụm.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo tập điểm hạt giống (toàn bộ X) và lặp _shift_point cho tới khi ||x_new - x||_2 < self.tol.
        # 2. Hợp nhất các điểm hội tụ nằm cách nhau nhỏ hơn self.bandwidth (hoặc bandwidth / 2) thành self.cluster_centers_.
        # 3. Gán mỗi mẫu ban đầu về tâm mode gần nhất để lưu self.labels_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán nhãn cụm cho dữ liệu mới theo tâm cực đại mật độ gần nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách từ X tới self.cluster_centers_ và trả về argmin.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(MeanShift())
