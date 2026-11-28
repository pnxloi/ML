import numpy as np

# Rời rạc hóa biến liên tục thành các khoảng (bins) nhị phân hoặc thứ tự.
class FeatureBinner:
    # Khởi tạo số khoảng n_bins và chiến lược chia (uniform, quantile).
    def __init__(self, n_bins=5, strategy='uniform'):
        self.n_bins = n_bins
        self.strategy = strategy
        self.bin_edges_ = []

    # Xác định các ngưỡng biên (bin edges) cho từng đặc trưng trong X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Với strategy='uniform': chia đều dải [min, max] thành n_bins khoảng.
        # 2. Với strategy='quantile': tính các giá trị phân vị tương ứng.
        # 3. Lưu ngưỡng biên vào self.bin_edges_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán chỉ số bin cho từng giá trị liên tục trong X.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Sử dụng np.digitize để ánh xạ giá trị vào bin tương ứng.
        # 2. Trả về ma trận chỉ số bin.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    binner = FeatureBinner(n_bins=4)
    print('FeatureBinner initialized successfully.')
