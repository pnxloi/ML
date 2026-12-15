import numpy as np


# Ô hồi quy cơ bản (Vanilla RNN Cell) tính trạng thái ẩn h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h).
class RNNCell:
    # Khởi tạo kích thước đầu vào, trạng thái ẩn và các ma trận trọng số.
    def __init__(self, input_size, hidden_size, random_state=None):
        rng = np.random.default_rng(random_state)
        self.W_xh = rng.normal(0.0, np.sqrt(1.0 / input_size), (input_size, hidden_size))
        self.W_hh = rng.normal(0.0, np.sqrt(1.0 / hidden_size), (hidden_size, hidden_size))
        self.b_h = np.zeros((1, hidden_size), dtype=float)

    # Bước truyền xuôi tại thời điểm t trả về (h_t, cache_t).
    def forward_step(self, x_t, h_prev):
        h_t = np.tanh(x_t @ self.W_xh + h_prev @ self.W_hh + self.b_h)
        return h_t, (x_t, h_prev, h_t)

    # Bước lan truyền ngược tại thời điểm t trả về (dx_t, dh_prev, dW_xh, dW_hh, db_h).
    def backward_step(self, dh_t, cache_t):
        x_t, h_prev, h_t = cache_t
        da = dh_t * (1.0 - h_t ** 2)
        dW_xh = x_t.T @ da
        dW_hh = h_prev.T @ da
        db_h = np.sum(da, axis=0, keepdims=True)
        return da @ self.W_xh.T, da @ self.W_hh.T, dW_xh, dW_hh, db_h


# Mạng Nơ-ron Hồi quy (RNN) xử lý chuỗi thời gian (N, T, D) với BPTT và Gradient Clipping.
class RecurrentNeuralNetwork:
    # Khởi tạo kích thước vào/ẩn/ra, tốc độ học, ngưỡng cắt gradient và seed.
    def __init__(self, input_size, hidden_size, output_size, lr=0.01, max_grad_norm=5.0, random_state=None):
        rng = np.random.default_rng(random_state)
        self.hidden_size = hidden_size
        self.lr = lr
        self.max_grad_norm = max_grad_norm
        self.cell = RNNCell(input_size, hidden_size, random_state=random_state)
        self.W_hy = rng.normal(0.0, np.sqrt(1.0 / hidden_size), (hidden_size, output_size))
        self.b_y = np.zeros((1, output_size), dtype=float)
        self._caches = []

    # Duỗi chuỗi thời gian qua RNNCell sinh đầu ra (N, T, output_size) và trạng thái ẩn cuối.
    def forward(self, X_seq, h0=None):
        X_seq = np.asarray(X_seq, dtype=float)
        n, T, _ = X_seq.shape
        h = np.zeros((n, self.hidden_size), dtype=float) if h0 is None else h0
        self._caches = []
        outputs = []
        for t in range(T):
            h, cache = self.cell.forward_step(X_seq[:, t, :], h)
            self._caches.append(cache)
            outputs.append(h @ self.W_hy + self.b_y)
        return np.stack(outputs, axis=1), h

    # Thực hiện BPTT có cộng dồn gradient chia sẻ trọng số, cắt chuẩn gradient và cập nhật tham số.
    def backward(self, dY_seq):
        n, T, _ = dY_seq.shape
        dh_next = np.zeros((n, self.hidden_size), dtype=float)
        dW_xh = np.zeros_like(self.cell.W_xh)
        dW_hh = np.zeros_like(self.cell.W_hh)
        db_h = np.zeros_like(self.cell.b_h)
        dW_hy = np.zeros_like(self.W_hy)
        db_y = np.zeros_like(self.b_y)

        for t in range(T - 1, -1, -1):
            _, _, h_t = self._caches[t]
            dy_t = dY_seq[:, t, :]
            dW_hy += h_t.T @ dy_t
            db_y += np.sum(dy_t, axis=0, keepdims=True)
            dh = dy_t @ self.W_hy.T + dh_next
            _, dh_next, g_xh, g_hh, g_bh = self.cell.backward_step(dh, self._caches[t])
            dW_xh += g_xh
            dW_hh += g_hh
            db_h += g_bh

        grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]
        params = [self.cell.W_xh, self.cell.W_hh, self.cell.b_h, self.W_hy, self.b_y]
        total_norm = float(np.sqrt(sum(np.sum(g ** 2) for g in grads)))
        scale = min(1.0, self.max_grad_norm / (total_norm + 1e-12))
        for p, g in zip(params, grads):
            p -= self.lr * scale * g
        return total_norm


if __name__ == "__main__":
    X_seq = np.random.default_rng(0).normal(size=(8, 5, 3))
    rnn = RecurrentNeuralNetwork(3, 6, 2, random_state=0)
    Y, h_T = rnn.forward(X_seq)
    norm = rnn.backward(np.ones_like(Y) / Y.size)
    print("RNN Y:", Y.shape, "h_T:", h_T.shape, "grad_norm:", round(norm, 4))
