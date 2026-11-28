import numpy as np

# Thuật toán OPTICS sắp xếp các điểm để xác định cấu trúc phân cụm mật độ biến thiên.
class OPTICS:
    # Khởi tạo số điểm tối thiểu min_samples và bán kính quét tối đa max_eps.
    def __init__(self, min_samples=5, max_eps=np.inf):
        self.min_samples = min_samples
        self.max_eps = max_eps
        self.ordering_ = []
        self.reachability_ = []

    # Xác định thứ tự duyệt điểm (Ordering) và khoảng cách khả đạt (Reachability Distance).
    def fit(self, X):
        # Hướng dẫn:
        # 1. Tính khoảng cách lõi (core distance) cho mọi điểm.
        # 2. Khởi tạo danh sách thứ tự duyệt và hàng đợi ưu tiên theo reachability distance.
        # 3. Duyệt và mở rộng danh sách điểm theo độ ưu tiên khoảng cách khả đạt nhỏ nhất.
        # 4. Lưu thứ tự vào ordering_ và khoảng cách khả đạt vào reachability_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    optics = OPTICS()
    print('OPTICS initialized successfully.')
