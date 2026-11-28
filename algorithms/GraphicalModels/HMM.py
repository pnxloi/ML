import numpy as np

# Mô hình Markov Ẩn (Hidden Markov Model) gồm ma trận chuyển trạng thái A, ma trận phát xạ B và phân phối ban đầu pi.
class HiddenMarkovModel:
    # Khởi tạo số trạng thái ẩn và số loại quan sát phát xạ.
    def __init__(self, n_states=2, n_emissions=2):
        self.n_states = n_states
        self.n_emissions = n_emissions
        self.pi = None
        self.A = None
        self.B = None

    # Ước lượng tham số HMM bằng thuật toán Baum-Welch (EM).
    def fit(self, observations, max_iters=100):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên ma trận pi, A, B thỏa mãn tổng xác suất bằng 1.
        # 2. Lặp qua các bước Expectation (E-step) và Maximization (M-step) cho đến khi hội tụ.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính xác suất quan sát chuỗi P(O | model) bằng Forward Algorithm.
    def score(self, observations):
        # Hướng dẫn:
        # 1. Áp dụng thuật toán Forward tính ma trận alpha.
        # 2. Trả về tổng alpha tại bước thời gian cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm score tại đây")

    # Tìm chuỗi trạng thái ẩn có xác suất cao nhất bằng thuật toán Viterbi.
    def decode(self, observations):
        # Hướng dẫn:
        # 1. Thiết lập bảng quy hoạch động Viterbi delta và con trỏ ngược psi.
        # 2. Truy vết lại đường đi có xác suất cực đại.
        raise NotImplementedError("Hãy tự cài đặt hàm decode tại đây")


if __name__ == "__main__":
    hmm = HiddenMarkovModel(n_states=3, n_emissions=4)
    print('HiddenMarkovModel initialized successfully.')
