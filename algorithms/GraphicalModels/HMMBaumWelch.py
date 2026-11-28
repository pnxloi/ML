import numpy as np

# Thuật toán Baum-Welch (EM) huấn luyện tham số HMM từ chuỗi quan sát không nhãn.
class HMMBaumWelch:
    # Khởi tạo số trạng thái ẩn, số vòng lặp tối đa và ngưỡng hội tụ log-likelihood.
    def __init__(self, n_states=2, max_iters=100, tol=1e-4):
        self.n_states = n_states
        self.max_iters = max_iters
        self.tol = tol

    # Ước lượng lại tham số pi, A, B qua các vòng lặp Expectation-Maximization.
    def fit(self, observations):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên pi, A, B ngẫu nhiên.
        # 2. Lặp:
        #    a. E-step: Tính ma trận alpha (Forward) và beta (Backward). Tính gamma_t(i) và xi_t(i, j).
        #    b. M-step: Cập nhật lại pi_new = gamma_0, A_new = sum(xi) / sum(gamma), B_new = sum(gamma tương ứng obs) / sum(gamma).
        #    c. Kiểm tra mức tăng Log-Likelihood so với tol để quyết định dừng.
        # 3. Trả về pi, A, B đã tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    bw = HMMBaumWelch()
    print('HMMBaumWelch initialized successfully.')
