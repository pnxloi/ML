import numpy as np
from algorithms.base import BaseLayer


# Lớp Inverted Dropout tắt ngẫu nhiên nơ-ron khi huấn luyện và bảo toàn kỳ vọng khi suy luận.
class DropoutLayer(BaseLayer):
    # Khởi tạo xác suất tắt nơ-ron drop_prob và seed ngẫu nhiên.
    def __init__(self, drop_prob=0.5, random_state=None):
        self.drop_prob = drop_prob
        self.rng = np.random.default_rng(random_state)
        self._mask = None

    # Áp dụng mặt nạ Bernoulli chia (1 - p) khi training=True.
    def forward(self, X, training=True):
        if not training or self.drop_prob <= 0.0:
            self._mask = None
            return X
        keep = 1.0 - self.drop_prob
        self._mask = (self.rng.random(X.shape) < keep) / keep
        return X * self._mask

    # Truyền ngược gradient qua đúng các nơ-ron hoạt động.
    def backward(self, d_out):
        return d_out if self._mask is None else d_out * self._mask


# Lớp Batch Normalization chuẩn hóa kích hoạt theo mini-batch kèm tham số học (gamma, beta).
class BatchNormalizationLayer(BaseLayer):
    # Khởi tạo số đặc trưng, hệ số trượt momentum cho suy luận và hằng số eps.
    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        self.momentum = momentum
        self.eps = eps
        self.gamma = np.ones((1, num_features), dtype=float)
        self.beta = np.zeros((1, num_features), dtype=float)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros((1, num_features), dtype=float)
        self.running_var = np.ones((1, num_features), dtype=float)
        self._cache = None

    # Chuẩn hóa theo thống kê mini-batch (train) hoặc thống kê trượt running stats (eval).
    def forward(self, X, training=True):
        if training:
            mu = np.mean(X, axis=0, keepdims=True)
            var = np.var(X, axis=0, keepdims=True)
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            inv_std = 1.0 / np.sqrt(var + self.eps)
            X_hat = (X - mu) * inv_std
            self._cache = (X_hat, inv_std, X.shape[0])
        else:
            X_hat = (X - self.running_mean) / np.sqrt(self.running_var + self.eps)
        return self.gamma * X_hat + self.beta

    # Tính gradient chính xác theo chuỗi (dgamma, dbeta, dX).
    def backward(self, d_out):
        X_hat, inv_std, n = self._cache
        self.dgamma = np.sum(d_out * X_hat, axis=0, keepdims=True)
        self.dbeta = np.sum(d_out, axis=0, keepdims=True)
        d_xhat = d_out * self.gamma
        return (inv_std / n) * (n * d_xhat - np.sum(d_xhat, axis=0, keepdims=True) - X_hat * np.sum(d_xhat * X_hat, axis=0, keepdims=True))

    # Trả về các cặp tham số và gradient của BatchNorm.
    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


# Lớp Layer Normalization chuẩn hóa trên trục đặc trưng của từng mẫu độc lập.
class LayerNormalizationLayer(BaseLayer):
    # Khởi tạo số đặc trưng và hằng số ổn định eps.
    def __init__(self, num_features, eps=1e-5):
        self.eps = eps
        self.gamma = np.ones((1, num_features), dtype=float)
        self.beta = np.zeros((1, num_features), dtype=float)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self._cache = None

    # Chuẩn hóa từng mẫu theo trung bình và phương sai trên trục cuối cùng.
    def forward(self, X, training=True):
        mu = np.mean(X, axis=-1, keepdims=True)
        var = np.var(X, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        X_hat = (X - mu) * inv_std
        self._cache = (X_hat, inv_std, X.shape[-1])
        return self.gamma * X_hat + self.beta

    # Lan truyền ngược tính dgamma, dbeta và dX trên trục đặc trưng.
    def backward(self, d_out):
        X_hat, inv_std, d = self._cache
        self.dgamma = np.sum(d_out * X_hat, axis=0, keepdims=True)
        self.dbeta = np.sum(d_out, axis=0, keepdims=True)
        d_xhat = d_out * self.gamma
        return (inv_std / d) * (d * d_xhat - np.sum(d_xhat, axis=-1, keepdims=True) - X_hat * np.sum(d_xhat * X_hat, axis=-1, keepdims=True))

    # Trả về các cặp tham số và gradient của LayerNorm.
    def params_and_grads(self):
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]


if __name__ == "__main__":
    X = np.random.default_rng(0).normal(5.0, 2.0, (16, 4))
    bn = BatchNormalizationLayer(4)
    ln = LayerNormalizationLayer(4)
    do = DropoutLayer(0.3, random_state=0)
    print("BN mean:", np.round(bn.forward(X).mean(axis=0), 3), "LN mean:", np.round(ln.forward(X).mean(axis=1)[:3], 3), "DO:", do.forward(X).shape)
