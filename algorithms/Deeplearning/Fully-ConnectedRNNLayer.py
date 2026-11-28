import numpy as np

# Tầng mạng hồi quy tuần hoàn cơ bản (Vanilla RNN Cell) xử lý chuỗi thời gian.
class FullyConnectedRNNLayer:
    # Khởi tạo trọng số đầu vào W_xh, trọng số trạng thái ẩn W_hh và bias.
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.W_xh = np.random.randn(input_dim, hidden_dim) * 0.01
        self.W_hh = np.random.randn(hidden_dim, hidden_dim) * 0.01
        self.b_h = np.zeros((1, hidden_dim))

    # Lan truyền trạng thái ẩn tuần tự qua từng bước thời gian: h_t = tanh(x_t @ W_xh + h_(t-1) @ W_hh + b).
    def forward(self, x_seq, h_init=None):
        # Hướng dẫn:
        # 1. Khởi tạo mảng lưu chuỗi trạng thái ẩn h_states.
        # 2. Lặp qua từng bước thời gian t trong chuỗi x_seq:
        #    h_t = np.tanh(x_t @ self.W_xh + h_prev @ self.W_hh + self.b_h).
        # 3. Trả về toàn bộ chuỗi trạng thái ẩn và trạng thái cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược qua thời gian (BPTT - Backpropagation Through Time) để cập nhật trọng số.
    def backward(self, grad_h_seq, lr=0.01):
        # Hướng dẫn:
        # 1. Khởi tạo tích lũy dW_xh, dW_hh, db_h bằng 0.
        # 2. Lặp lùi thời gian từ bước cuối cùng về bước đầu tiên:
        #    Tính gradient qua hàm tanh và cộng dồn vào các ma trận trọng số.
        # 3. Cập nhật trọng số theo learning rate và trả về gradient đầu vào dx_seq.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    rnn_cell = FullyConnectedRNNLayer(8, 16)
    print('FullyConnectedRNNLayer initialized successfully.')
