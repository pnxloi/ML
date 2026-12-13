import numpy as np


# Mô hình Markov Ẩn rời rạc (HMM) tích hợp 3 bài toán kinh điển: Forward-Backward, Viterbi và Baum-Welch (EM).
class HiddenMarkovModel:
    # Khởi tạo số trạng thái ẩn N, số ký hiệu quan sát M và tham số (pi, A, B).
    def __init__(self, n_states, n_observations, random_state=None):
        self.n_states = n_states
        self.n_observations = n_observations
        self.random_state = random_state
        self.pi_ = None  # Phân phối trạng thái khởi đầu (N,)
        self.A_ = None   # Ma trận chuyển trạng thái (N, N)
        self.B_ = None   # Ma trận phát xạ (N, M)

    # Thuật toán Forward có chuẩn hóa scaling factor c_t (tránh underflow) trả về alpha_hat và log P(O | lambda).
    def forward(self, obs_seq):
        # Hướng dẫn:
        # 1. t = 0: alpha[0] = pi * B[:, obs[0]]; c[0] = 1 / (sum(alpha[0]) + 1e-15); alpha_hat[0] = alpha[0] * c[0].
        # 2. Với t = 1..T-1: alpha[t] = (alpha_hat[t-1] @ A) * B[:, obs[t]]; chuẩn hóa bằng c[t] = 1 / sum(alpha[t]).
        # 3. Tính log-likelihood chính xác: log_prob = -np.sum(np.log(c)).
        # 4. Trả về (alpha_hat, c, log_prob).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Thuật toán Backward sử dụng cùng hệ số chuẩn hóa c_t từ bước Forward.
    def backward(self, obs_seq, c):
        # Hướng dẫn:
        # 1. Khởi tạo beta_hat[T - 1] = c[T - 1] * ones(N).
        # 2. Duyệt ngược t = T-2..0: beta_hat[t] = (A @ (B[:, obs[t+1]] * beta_hat[t+1])) * c[t].
        # 3. Trả về ma trận beta_hat kích thước (T, N).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")

    # Thuật toán Viterbi trong miền log tìm chuỗi trạng thái ẩn có xác suất hậu nghiệm lớn nhất (MAP).
    def viterbi(self, obs_seq):
        # Hướng dẫn:
        # 1. Chuyển pi, A, B sang log-space (log(p + 1e-15)) để đổi phép nhân thành phép cộng.
        # 2. Quy hoạch động: delta[t, j] = max_i(delta[t-1, i] + log_A[i, j]) + log_B[j, obs[t]], lưu con trỏ psi[t, j].
        # 3. Truy vết ngược từ argmax(delta[T - 1]) để khôi phục chuỗi trạng thái tối ưu best_path.
        raise NotImplementedError("Hãy tự cài đặt hàm viterbi tại đây")

    # Thuật toán Baum-Welch (EM cho HMM) ước lượng (pi, A, B) cực đại hóa log-likelihood trên tập chuỗi quan sát.
    def fit(self, sequences, max_iters=100, tol=1e-4):
        # Hướng dẫn:
        # 1. Khởi tạo ngẫu nhiên (pi, A, B) chuẩn hóa từng hàng có tổng bằng 1.
        # 2. E-step: với từng chuỗi, chạy forward/backward tính hậu nghiệm nút gamma_t(i) và hậu nghiệm cạnh xi_t(i, j).
        # 3. M-step: cập nhật pi, A, B từ tổng kỳ vọng gamma, xi trên mọi chuỗi (cộng eps nhỏ tránh chia 0).
        # 4. Dừng sớm khi |log_prob_new - log_prob_old| < self.tol.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    print(HiddenMarkovModel(n_states=3, n_observations=4))
