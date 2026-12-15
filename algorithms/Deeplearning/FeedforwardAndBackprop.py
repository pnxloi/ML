import numpy as np
from algorithms.base import BaseLayer
from algorithms.utils import one_hot, sigmoid, softmax


# Lớp kết nối đầy đủ (Dense Layer) với khởi tạo Xavier/He và lan truyền ngược Reverse-mode AD.
class DenseLayer(BaseLayer):
    # Khởi tạo trọng số W và bias b cho phép ánh xạ từ in_features sang out_features.
    def __init__(self, in_features, out_features, init="he", random_state=None):
        rng = np.random.default_rng(random_state)
        scale = np.sqrt(2.0 / in_features) if init == "he" else np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.normal(0.0, scale, size=(in_features, out_features))
        self.b = np.zeros((1, out_features), dtype=float)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x_cache = None

    # Lan truyền xuôi Z = X @ W + b.
    def forward(self, X, training=True):
        self._x_cache = X
        return X @ self.W + self.b

    # Lan truyền ngược tính dW, db và trả về gradient theo đầu vào dX.
    def backward(self, d_out):
        self.dW = self._x_cache.T @ d_out
        self.db = np.sum(d_out, axis=0, keepdims=True)
        return d_out @ self.W.T

    # Trả về các cặp (tham số, gradient) cho bộ tối ưu.
    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


# Lớp kích hoạt phi tuyến hỗ trợ ReLU, LeakyReLU, Sigmoid và Tanh.
class ActivationLayer(BaseLayer):
    # Khởi tạo tên hàm kích hoạt và độ dốc âm alpha cho LeakyReLU.
    def __init__(self, activation="relu", alpha=0.01):
        self.activation = activation
        self.alpha = alpha
        self._z = None
        self._a = None

    # Áp dụng hàm kích hoạt phi tuyến lên tiền kích hoạt Z.
    def forward(self, Z, training=True):
        self._z = Z
        if self.activation == "relu":
            self._a = np.maximum(0.0, Z)
        elif self.activation == "leaky_relu":
            self._a = np.where(Z > 0.0, Z, self.alpha * Z)
        elif self.activation == "sigmoid":
            self._a = sigmoid(Z)
        elif self.activation == "tanh":
            self._a = np.tanh(Z)
        else:
            raise ValueError(f"Hàm kích hoạt không hỗ trợ: {self.activation}")
        return self._a

    # Nhân gradient thượng nguồn với đạo hàm cục bộ f'(Z).
    def backward(self, d_out):
        if self.activation == "relu":
            return d_out * (self._z > 0.0)
        if self.activation == "leaky_relu":
            return d_out * np.where(self._z > 0.0, 1.0, self.alpha)
        if self.activation == "sigmoid":
            return d_out * (self._a * (1.0 - self._a))
        return d_out * (1.0 - self._a ** 2)


# Mạng truyền thẳng nhiều tầng (MLP) lắp ghép bất kỳ chuỗi BaseLayer nào (LSP & OCP).
class MultilayerPerceptron:
    # Khởi tạo danh sách tầng, hàm mất mát ('cross_entropy' hoặc 'mse') và tốc độ học.
    def __init__(self, layers, loss="cross_entropy", lr=0.05):
        self.layers = list(layers)
        self.loss = loss
        self.lr = lr

    # Truyền xuôi dữ liệu X qua toàn bộ chuỗi tầng.
    def forward(self, X, training=True):
        out = np.asarray(X, dtype=float)
        for layer in self.layers:
            out = layer.forward(out, training=training)
        return out

    # Thực hiện một bước huấn luyện (forward -> loss -> backward -> cập nhật trọng số) và trả về loss.
    def train_step(self, X, y):
        logits = self.forward(X, training=True)
        n = logits.shape[0]
        if self.loss == "cross_entropy":
            probs = softmax(logits, axis=1)
            Y_oh = one_hot(y, logits.shape[1]) if np.asarray(y).ndim == 1 else np.asarray(y, dtype=float)
            loss_val = float(-np.mean(np.sum(Y_oh * np.log(probs + 1e-12), axis=1)))
            grad = (probs - Y_oh) / n
        else:
            y_arr = np.asarray(y, dtype=float).reshape(logits.shape)
            diff = logits - y_arr
            loss_val = float(0.5 * np.mean(diff ** 2))
            grad = diff / n

        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        for layer in self.layers:
            for param, g in layer.params_and_grads():
                param -= self.lr * g
        return loss_val

    # Dự đoán nhãn lớp hoặc giá trị hồi quy ở chế độ inference.
    def predict(self, X):
        out = self.forward(X, training=False)
        return np.argmax(out, axis=1) if self.loss == "cross_entropy" else out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    mlp = MultilayerPerceptron([DenseLayer(2, 16, random_state=0), ActivationLayer("relu"), DenseLayer(16, 2, random_state=1)], lr=0.2)
    for _ in range(250):
        mlp.train_step(X, y)
    print("MLP XOR acc:", float(np.mean(mlp.predict(X) == y)))
