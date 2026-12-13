import numpy as np


# Rời rạc hóa đặc trưng liên tục thành các khoảng (Equal-Width hoặc Equal-Frequency/Quantile).
class FeatureBinner:
    # Khởi tạo số thùng n_bins và chiến lược chia ('uniform' hoặc 'quantile').
    def __init__(self, n_bins=5, strategy="quantile"):
        self.n_bins = n_bins
        self.strategy = strategy
        self.bin_edges_ = []

    # Xác định các mốc biên (bin edges) cho từng cột của X.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Với từng cột j của X:
        #    - Nếu strategy == 'uniform': dùng np.linspace(min, max, n_bins + 1).
        #    - Nếu strategy == 'quantile': dùng np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)).
        # 2. Xử lý các mốc trùng nhau (np.unique) và lưu danh sách mốc vào self.bin_edges_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Gán chỉ số thùng rời rạc [0, n_bins - 1] cho từng giá trị trong X.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Với mỗi cột j, dùng np.digitize(X[:, j], self.bin_edges_[j][1:-1]).
        # 2. Ghép các cột kết quả thành ma trận số nguyên và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


# Mở rộng không gian đặc trưng thành các đơn thức đa thức bậc <= degree và số hạng tương tác.
class PolynomialFeatures:
    # Khởi tạo bậc đa thức tối đa, tùy chọn chỉ lấy tương tác và có thêm cột bias hay không.
    def __init__(self, degree=2, interaction_only=False, include_bias=True):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.powers_ = None

    # Sinh tất cả tổ hợp số mũ (k_1, ..., k_d) thỏa tổng <= degree (hoặc k_j in {0, 1} nếu interaction_only).
    def fit(self, X):
        # Hướng dẫn:
        # 1. Lấy số đặc trưng d = X.shape[1].
        # 2. Sinh danh sách các tuple chỉ số đặc trưng cho từng bậc m = 0..degree
        #    (dùng tổ hợp có lặp nếu interaction_only=False, không lặp nếu interaction_only=True).
        # 3. Lưu biểu diễn số mũ vào self.powers_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính ma trận đặc trưng mở rộng Phi(X) theo self.powers_.
    def transform(self, X):
        # Hướng dẫn:
        # 1. Khởi tạo danh sách cột (thêm cột np.ones((N, 1)) nếu self.include_bias=True).
        # 2. Với mỗi tổ hợp chỉ số trong self.powers_, nhân các cột tương ứng của X bằng np.prod.
        # 3. Ghép ngang bằng np.column_stack và trả về ma trận kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm transform tại đây")


if __name__ == "__main__":
    print(FeatureBinner(), PolynomialFeatures())
