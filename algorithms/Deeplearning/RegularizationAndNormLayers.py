import numpy as np


# Lớp Inverted Dropout tắt ngẫu nhiên nơ-ron khi huấn luyện và giữ nguyên tỷ lệ kỳ vọng khi suy luận.
class DropoutLayer:
    # Khởi tạo xác suất loại bỏ p in [0, 1) và seed ngẫu nhiên.
    def __init__(self, drop_prob=0.5, random_state=None):
        self.drop_prob = drop_prob
        self.random_state = random_state
        self.mask_ = None

    # Áp dụng mặt nạ Bernoulli chia cho (1 - p) ở chế độ training; trả thẳng X ở chế độ inference.
    def forward(self, X, training=True):
        # Hướng dẫn:
        # 1. Nếu không phải training hoặc drop_prob == 0: trả về X nguyên vẹn.
        # 2. Sinh mặt nạ keep = (rng.random(X.shape) >= self.drop_prob) / (1.0 - self.drop_prob).
        # 3. Lưu self.mask_ = keep và trả về X * keep.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Truyền ngược gradient qua đúng các nơ-ron được giữ hoạt động ở lượt forward.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Trả về dOut * self.mask_.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp Batch Normalization chuẩn hóa kích hoạt theo mini-batch kèm tham số học (gamma, beta) và running stats.
class BatchNormalizationLayer:
    # Khởi tạo số đặc trưng num_features, hệ số trượt momentum cho suy luận và hằng số eps.
    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))
        self.cache_ = None

    # Chuẩn hóa theo thống kê mini-batch khi train (cập nhật running_mean/var) hoặc dùng running stats khi eval.
    def forward(self, X, training=True):
        # Hướng dẫn:
        # 1. Khi training=True: tính mu, var theo axis=0; cập nhật running_mean và running_var bằng EMA.
        #    Chuẩn hóa X_hat = (X - mu) / sqrt(var + eps), lưu cache (X_hat, inv_std, N) cho backward.
        # 2. Khi training=False: chuẩn hóa bằng self.running_mean và self.running_var.
        # 3. Trả về self.gamma * X_hat + self.beta.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Tính gradient chính xác theo chuỗi (dgamma, dbeta, dX) có tính đến sự phụ thuộc của mu và var vào X.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Tính self.dgamma = sum(dOut * X_hat, axis=0) và self.dbeta = sum(dOut, axis=0).
        # 2. Dùng công thức rút gọn 1 dòng cho dX:
        #    dX_hat = dOut * gamma; dX = (inv_std / N) * (N * dX_hat - sum(dX_hat) - X_hat * sum(dX_hat * X_hat)).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp Layer Normalization chuẩn hóa trên trục đặc trưng của từng mẫu độc lập (không phụ thuộc kích thước batch).
class LayerNormalizationLayer:
    # Khởi tạo số chiều đặc trưng và hằng số ổn định eps.
    def __init__(self, num_features, eps=1e-5):
        self.num_features = num_features
        self.eps = eps
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.cache_ = None

    # Chuẩn hóa từng hàng (mỗi mẫu) theo trung bình và phương sai trên axis=-1.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Tính mu = mean(X, axis=-1, keepdims=True) và var = var(X, axis=-1, keepdims=True).
        # 2. Tính X_hat = (X - mu) / sqrt(var + eps), lưu cache và trả về gamma * X_hat + beta.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược tính dgamma, dbeta và dX trên từng mẫu theo trục đặc trưng.
    def backward(self, dOut):
        # Hướng dẫn:
        # 1. Tương tự BatchNorm nhưng tổng rút gọn thực hiện trên axis=-1 thay vì axis=0.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    print(DropoutLayer(), BatchNormalizationLayer(8), LayerNormalizationLayer(8))
