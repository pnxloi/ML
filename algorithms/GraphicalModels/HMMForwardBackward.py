import numpy as np

# Thuật toán Forward-Backward tính xác suất chuỗi quan sát và xác suất hậu nghiệm từng trạng thái.
class HMMForwardBackward:
    # Khởi tạo ma trận chuyển trạng thái A, phát xạ B và phân phối khởi đầu pi.
    def __init__(self, A, B, pi):
        self.A = A
        self.B = B
        self.pi = pi

    # Tính ma trận xác suất xuôi alpha_t(i) = P(o_1...o_t, q_t=S_i | model).
    def forward(self, observations):
        # Hướng dẫn:
        # 1. Bước khởi tạo: alpha_0(i) = pi_i * B_i(o_0).
        # 2. Bước quy nạp: alpha_t(j) = [sum_i alpha_(t-1)(i) * A_ij] * B_j(o_t).
        # 3. Trả về ma trận alpha (T x n_states).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Tính ma trận xác suất ngược beta_t(i) = P(o_(t+1)...o_T | q_t=S_i, model).
    def backward(self, observations):
        # Hướng dẫn:
        # 1. Bước khởi tạo: beta_(T-1)(i) = 1 cho mọi trạng thái i.
        # 2. Bước lùi: beta_t(i) = sum_j A_ij * B_j(o_(t+1)) * beta_(t+1)(j).
        # 3. Trả về ma trận beta (T x n_states).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")

    # Tính xác suất hậu nghiệm gamma_t(i) = P(q_t = S_i | O, model).
    def posterior(self, observations):
        # Hướng dẫn:
        # 1. Gọi forward() và backward().
        # 2. Tính gamma_t(i) = (alpha_t(i) * beta_t(i)) / P(O | model).
        # 3. Trả về ma trận xác suất hậu nghiệm gamma.
        raise NotImplementedError("Hãy tự cài đặt hàm posterior tại đây")


if __name__ == "__main__":
    A = np.array([[0.7, 0.3], [0.4, 0.6]])
    B = np.array([[0.5, 0.5], [0.1, 0.9]])
    pi = np.array([0.5, 0.5])
    fb = HMMForwardBackward(A, B, pi)
    print('HMMForwardBackward initialized successfully.')
