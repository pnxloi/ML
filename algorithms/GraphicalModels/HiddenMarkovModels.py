import numpy as np


# Mô hình Markov Ẩn rời rạc (HMM) tích hợp Forward-Backward chuẩn hóa, Viterbi log-space và Baum-Welch (EM).
class HiddenMarkovModel:
    # Khởi tạo số trạng thái ẩn, số ký hiệu quan sát và seed ngẫu nhiên.
    def __init__(self, n_states, n_observations, random_state=None):
        self.n_states = n_states
        self.n_observations = n_observations
        self.random_state = random_state
        self.pi_ = None
        self.A_ = None
        self.B_ = None

    # Khởi tạo tham số (pi, A, B) ngẫu nhiên chuẩn hóa theo phân phối xác suất.
    def _init_params(self):
        rng = np.random.default_rng(self.random_state)
        pi = rng.random(self.n_states)
        A = rng.random((self.n_states, self.n_states))
        B = rng.random((self.n_states, self.n_observations))
        self.pi_ = pi / np.sum(pi)
        self.A_ = A / np.sum(A, axis=1, keepdims=True)
        self.B_ = B / np.sum(B, axis=1, keepdims=True)

    # Thuật toán Forward có hệ số chuẩn hóa c_t trả về (alpha_hat, c, log_likelihood).
    def forward(self, obs_seq):
        obs = np.asarray(obs_seq, dtype=int)
        T = obs.shape[0]
        alpha = np.zeros((T, self.n_states), dtype=float)
        c = np.zeros(T, dtype=float)
        alpha[0] = self.pi_ * self.B_[:, obs[0]]
        c[0] = 1.0 / (np.sum(alpha[0]) + 1e-15)
        alpha[0] *= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A_) * self.B_[:, obs[t]]
            c[t] = 1.0 / (np.sum(alpha[t]) + 1e-15)
            alpha[t] *= c[t]
        return alpha, c, float(-np.sum(np.log(c + 1e-15)))

    # Thuật toán Backward sử dụng cùng hệ số chuẩn hóa c_t từ bước Forward.
    def backward(self, obs_seq, c):
        obs = np.asarray(obs_seq, dtype=int)
        T = obs.shape[0]
        beta = np.zeros((T, self.n_states), dtype=float)
        beta[T - 1] = c[T - 1]
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A_ @ (self.B_[:, obs[t + 1]] * beta[t + 1])) * c[t]
        return beta

    # Thuật toán Viterbi trong miền log tìm chuỗi trạng thái ẩn có xác suất hậu nghiệm lớn nhất.
    def viterbi(self, obs_seq):
        obs = np.asarray(obs_seq, dtype=int)
        T = obs.shape[0]
        log_pi = np.log(self.pi_ + 1e-15)
        log_A = np.log(self.A_ + 1e-15)
        log_B = np.log(self.B_ + 1e-15)
        delta = np.zeros((T, self.n_states), dtype=float)
        psi = np.zeros((T, self.n_states), dtype=int)
        delta[0] = log_pi + log_B[:, obs[0]]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_A
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = np.max(scores, axis=0) + log_B[:, obs[t]]
        path = np.zeros(T, dtype=int)
        path[T - 1] = int(np.argmax(delta[T - 1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    # Ước lượng tham số (pi, A, B) trên tập chuỗi quan sát bằng thuật toán Baum-Welch (EM).
    def fit(self, sequences, max_iters=50, tol=1e-4):
        if self.pi_ is None:
            self._init_params()
        prev_ll = -np.inf
        for _ in range(max_iters):
            pi_acc = np.zeros(self.n_states)
            A_num = np.zeros((self.n_states, self.n_states))
            A_den = np.zeros(self.n_states)
            B_num = np.zeros((self.n_states, self.n_observations))
            B_den = np.zeros(self.n_states)
            total_ll = 0.0

            for seq in sequences:
                obs = np.asarray(seq, dtype=int)
                alpha, c, ll = self.forward(obs)
                beta = self.backward(obs, c)
                total_ll += ll
                gamma = alpha * beta
                gamma /= np.sum(gamma, axis=1, keepdims=True) + 1e-15
                pi_acc += gamma[0]
                for t in range(obs.shape[0] - 1):
                    xi = (alpha[t][:, None] * self.A_) * (self.B_[:, obs[t + 1]] * beta[t + 1])[None, :]
                    xi /= np.sum(xi) + 1e-15
                    A_num += xi
                    A_den += gamma[t]
                for t, o in enumerate(obs):
                    B_num[:, o] += gamma[t]
                B_den += np.sum(gamma, axis=0)

            self.pi_ = (pi_acc + 1e-12) / np.sum(pi_acc + 1e-12)
            self.A_ = (A_num + 1e-12) / (A_den[:, None] + 1e-12 * self.n_states)
            self.B_ = (B_num + 1e-12) / (B_den[:, None] + 1e-12 * self.n_observations)
            if abs(total_ll - prev_ll) < tol:
                break
            prev_ll = total_ll
        return self


if __name__ == "__main__":
    hmm = HiddenMarkovModel(2, 3, random_state=0).fit([[0, 0, 1, 2, 2, 1, 0, 0], [2, 2, 1, 0, 0, 1, 2]])
    print("HMM Viterbi:", hmm.viterbi([0, 0, 1, 2, 2]))
