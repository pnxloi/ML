import numpy as np
from algorithms.base import BaseLayer


# Lớp đệm biên 2D hỗ trợ Zero Padding và Constant Padding cho tensor (N, C, H, W).
class PaddingLayer(BaseLayer):
    # Khởi tạo bề rộng đệm pad và hằng số đệm constant_value.
    def __init__(self, pad=1, constant_value=0.0):
        self.pad = pad
        self.constant_value = constant_value

    # Đệm biên hai chiều không gian (H, W).
    def forward(self, X, training=True):
        if self.pad == 0:
            return X
        return np.pad(X, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)), mode="constant", constant_values=self.constant_value)

    # Cắt bỏ viền đệm khi lan truyền ngược gradient.
    def backward(self, d_out):
        if self.pad == 0:
            return d_out
        return d_out[:, :, self.pad : -self.pad, self.pad : -self.pad]


# Lớp tích chập 2D (Cross-Correlation) cho tensor (N, C, H, W) hỗ trợ stride và padding.
class Conv2DLayer(BaseLayer):
    # Khởi tạo số kênh vào/ra, kích thước bộ lọc, stride, padding và seed.
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, random_state=None):
        rng = np.random.default_rng(random_state)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = rng.normal(0.0, scale, size=(out_channels, in_channels, kernel_size, kernel_size))
        self.b = np.zeros(out_channels, dtype=float)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x_pad = None

    # Lan truyền xuôi tích chập 2D trên tensor ảnh 4D.
    def forward(self, X, training=True):
        k, s, p = self.kernel_size, self.stride, self.padding
        X_pad = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p))) if p > 0 else X
        self._x_pad = X_pad
        n, _, H, W = X_pad.shape
        H_out = (H - k) // s + 1
        W_out = (W - k) // s + 1
        out = np.zeros((n, self.W.shape[0], H_out, W_out), dtype=float)
        for i in range(H_out):
            for j in range(W_out):
                patch = X_pad[:, :, i * s : i * s + k, j * s : j * s + k]
                out[:, :, i, j] = np.tensordot(patch, self.W, axes=([1, 2, 3], [1, 2, 3])) + self.b
        return out

    # Lan truyền ngược tính dW, db và gradient đầu vào dX.
    def backward(self, d_out):
        k, s, p = self.kernel_size, self.stride, self.padding
        X_pad = self._x_pad
        dX_pad = np.zeros_like(X_pad)
        self.dW = np.zeros_like(self.W)
        self.db = np.sum(d_out, axis=(0, 2, 3))
        _, _, H_out, W_out = d_out.shape
        for i in range(H_out):
            for j in range(W_out):
                patch = X_pad[:, :, i * s : i * s + k, j * s : j * s + k]
                grad_ij = d_out[:, :, i, j]
                self.dW += np.tensordot(grad_ij, patch, axes=([0], [0]))
                dX_pad[:, :, i * s : i * s + k, j * s : j * s + k] += np.tensordot(grad_ij, self.W, axes=([1], [0]))
        return dX_pad[:, :, p:-p, p:-p] if p > 0 else dX_pad

    # Trả về các cặp tham số và gradient của Conv2D.
    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


# Lớp Max Pooling 2D giảm kích thước không gian và định tuyến gradient qua vị trí cực đại.
class MaxPooling2DLayer(BaseLayer):
    # Khởi tạo kích thước cửa sổ pool_size và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self._x_cache = None

    # Lấy giá trị lớn nhất trên từng cửa sổ không gian.
    def forward(self, X, training=True):
        self._x_cache = X
        n, c, H, W = X.shape
        p, s = self.pool_size, self.stride
        H_out, W_out = (H - p) // s + 1, (W - p) // s + 1
        out = np.zeros((n, c, H_out, W_out), dtype=float)
        for i in range(H_out):
            for j in range(W_out):
                out[:, :, i, j] = np.max(X[:, :, i * s : i * s + p, j * s : j * s + p], axis=(2, 3))
        return out

    # Truyền ngược gradient về đúng vị trí đạt cực đại trên mỗi cửa sổ.
    def backward(self, d_out):
        X = self._x_cache
        p, s = self.pool_size, self.stride
        dX = np.zeros_like(X)
        _, _, H_out, W_out = d_out.shape
        for i in range(H_out):
            for j in range(W_out):
                patch = X[:, :, i * s : i * s + p, j * s : j * s + p]
                mask = patch == np.max(patch, axis=(2, 3), keepdims=True)
                dX[:, :, i * s : i * s + p, j * s : j * s + p] += mask * d_out[:, :, i, j][:, :, None, None]
        return dX


# Lớp Average Pooling 2D tính trung bình cục bộ và phân phối đều gradient khi lan truyền ngược.
class AvgPooling2DLayer(BaseLayer):
    # Khởi tạo kích thước cửa sổ pool_size và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self._in_shape = None

    # Tính trung bình trên mỗi cửa sổ không gian.
    def forward(self, X, training=True):
        self._in_shape = X.shape
        n, c, H, W = X.shape
        p, s = self.pool_size, self.stride
        H_out, W_out = (H - p) // s + 1, (W - p) // s + 1
        out = np.zeros((n, c, H_out, W_out), dtype=float)
        for i in range(H_out):
            for j in range(W_out):
                out[:, :, i, j] = np.mean(X[:, :, i * s : i * s + p, j * s : j * s + p], axis=(2, 3))
        return out

    # Phân phối đều gradient d_out / (pool_size^2) về từng cửa sổ đầu vào.
    def backward(self, d_out):
        p, s = self.pool_size, self.stride
        dX = np.zeros(self._in_shape, dtype=float)
        _, _, H_out, W_out = d_out.shape
        for i in range(H_out):
            for j in range(W_out):
                dX[:, :, i * s : i * s + p, j * s : j * s + p] += (d_out[:, :, i, j][:, :, None, None]) / (p * p)
        return dX


# Lớp phóng đại không gian UpSampling 2D kiểu Nearest-Neighbor.
class UpSampling2DLayer(BaseLayer):
    # Khởi tạo hệ số phóng đại nguyên scale_factor.
    def __init__(self, scale_factor=2):
        self.scale_factor = scale_factor

    # Nhân bản pixel theo hệ số scale_factor trên hai chiều H và W.
    def forward(self, X, training=True):
        return np.repeat(np.repeat(X, self.scale_factor, axis=2), self.scale_factor, axis=3)

    # Cộng gộp gradient từng khối (s x s) về 1 pixel đầu vào.
    def backward(self, d_out):
        n, c, H, W = d_out.shape
        s = self.scale_factor
        return d_out.reshape(n, c, H // s, s, W // s, s).sum(axis=(3, 5))


# Lớp biến đổi hình dạng tensor (Flatten từ 4D sang 2D hoặc Reshape theo shape đích).
class FlattenReshapeLayer(BaseLayer):
    # Khởi tạo target_shape (None tương ứng Flatten giữ chiều batch N).
    def __init__(self, target_shape=None):
        self.target_shape = target_shape
        self._orig_shape = None

    # Biến đổi hình dạng tensor và lưu shape ban đầu.
    def forward(self, X, training=True):
        self._orig_shape = X.shape
        return X.reshape(X.shape[0], -1) if self.target_shape is None else X.reshape(self.target_shape)

    # Khôi phục hình dạng gradient về shape gốc.
    def backward(self, d_out):
        return d_out.reshape(self._orig_shape)


# Mạng Tích chập (CNN) điều phối chuỗi BaseLayer (Conv, Pool, Flatten, Dense).
class ConvolutionalNeuralNetwork:
    # Khởi tạo danh sách các tầng cấu thành CNN.
    def __init__(self, layers):
        self.layers = list(layers)

    # Truyền xuôi tensor ảnh qua toàn bộ các tầng.
    def forward(self, X, training=True):
        out = np.asarray(X, dtype=float)
        for layer in self.layers:
            out = layer.forward(out, training=training)
        return out

    # Lan truyền ngược gradient từ tầng cuối về tầng đầu tiên.
    def backward(self, d_loss):
        grad = d_loss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad


if __name__ == "__main__":
    from algorithms.Deeplearning.FeedforwardAndBackprop import ActivationLayer, DenseLayer
    X = np.random.default_rng(0).normal(size=(4, 1, 8, 8))
    cnn = ConvolutionalNeuralNetwork([
        Conv2DLayer(1, 2, kernel_size=3, padding=1, random_state=0),
        ActivationLayer("relu"),
        MaxPooling2DLayer(2, 2),
        FlattenReshapeLayer(),
        DenseLayer(2 * 4 * 4, 3, random_state=1),
    ])
    out = cnn.forward(X)
    grad_in = cnn.backward(np.ones_like(out))
    print("CNN out:", out.shape, "grad_in:", grad_in.shape)
