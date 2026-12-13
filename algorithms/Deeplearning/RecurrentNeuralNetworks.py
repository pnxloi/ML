import numpy as np


# Ô hồi quy cơ bản (Vanilla RNN Cell) tính trạng thái ẩn h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h).
class RNNCell:
    # Khởi tạo kích thước đầu vào input_size và kích thước trạng thái ẩn hidden_size.
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.W_xh = None
        self.W_hh = None
        self.b_h = None

    # Bước truyền xuôi tại một thời điểm t trả về (h_t, cache_t).
    def forward_step(self, x_t, h_prev):
        # Hướng dẫn:
        # 1. Tính a_t = x_t @ W_xh + h_prev @ W_hh + b_h và h_t = np.tanh(a_t).
        # 2. Trả về (h_t, (x_t, h_prev, h_t)).
        raise NotImplementedError("Hãy tự cài đặt hàm forward_step tại đây")

    # Bước lan truyền ngược tại thời điểm t nhận dh_t và trả về (dx_t, dh_prev, dW_xh, dW_hh, db_h).
    def backward_step(self, dh_t, cache_t):
        # Hướng dẫn:
        # 1. Đạo hàm qua tanh: da_t = dh_t * (1.0 - h_t ** 2).
        # 2. Tính dW_xh = x_t.T @ da_t, dW_hh = h_prev.T @ da_t, db_h = sum(da_t, axis=0).
        # 3. Tính dx_t = da_t @ W_xh.T và dh_prev = da_t @ W_hh.T.
        raise NotImplementedError("Hãy tự cài đặt hàm backward_step tại đây")


# Mạng Nơ-ron Hồi quy (RNN) xử lý chuỗi thời gian với Backpropagation Through Time (BPTT) và Gradient Clipping.
class RecurrentNeuralNetwork:
    # Khởi tạo kích thước vào/ẩn/ra và ngưỡng cắt gradient max_grad_norm chống bùng nổ gradient.
    def __init__(self, input_size, hidden_size, output_size, max_grad_norm=5.0):
        self.cell = RNNCell(input_size, hidden_size)
        self.output_size = output_size
        self.max_grad_norm = max_grad_norm
        self.W_hy = None
        self.b_y = None
        self.caches_ = []

    # Duỗi chuỗi thời gian (N, T, D) qua RNNCell để sinh chuỗi đầu ra (N, T, output_size) và trạng thái cuối.
    def forward(self, X_seq, h0=None):
        # Hướng dẫn:
        # 1. Khởi tạo h_t = zeros((N, hidden_size)) nếu h0 is None.
        # 2. Lặp t = 0..T-1: gọi self.cell.forward_step(X_seq[:, t, :], h_t), lưu cache và tính y_t = h_t @ W_hy + b_y.
        # 3. Ghép đầu ra theo trục thời gian và trả về (Y_seq, h_T).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược theo thời gian (BPTT), cộng dồn gradient chia sẻ trọng số và áp dụng norm clipping.
    def backward(self, dY_seq):
        # Hướng dẫn:
        # 1. Khởi tạo dh_next = zeros((N, hidden_size)) và các bộ tích lũy dW_xh, dW_hh, db_h, dW_hy, db_y = 0.
        # 2. Duyệt ngược t = T-1..0: tính dh_t = dY_seq[:, t, :] @ W_hy.T + dh_next và gọi self.cell.backward_step.
        # 3. Áp dụng Global Gradient Norm Clipping nếu tổng chuẩn L2 > self.max_grad_norm trước khi trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    print(RNNCell(4, 8), RecurrentNeuralNetwork(4, 8, 2))
