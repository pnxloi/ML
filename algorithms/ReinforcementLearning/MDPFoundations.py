import numpy as np


# Mô hình Quá trình Quyết định Markov hữu hạn (Finite MDP) biểu diễn bộ 5 (S, A, P, R, gamma).
class MarkovDecisionProcess:
    # Khởi tạo số trạng thái, số hành động, tensor chuyển P[s, a, s'], phần thưởng R[s, a, s'] và gamma.
    def __init__(self, n_states, n_actions, P, R, gamma=0.95):
        self.n_states = n_states
        self.n_actions = n_actions
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.gamma = gamma

    # Tính ma trận phần thưởng kỳ vọng tức thời R(s, a).
    def expected_reward(self):
        return np.sum(self.P * self.R, axis=2)

    # Tính một bước toán tử kỳ vọng Bellman (T^pi V)(s) cho chính sách pi (S, A).
    def bellman_expectation_backup(self, V, policy):
        q = self.expected_reward() + self.gamma * np.tensordot(self.P, V, axes=([2], [0]))
        return np.sum(policy * q, axis=1)


# Bộ đánh giá chính sách giải phương trình kỳ vọng Bellman theo cả dạng giải tích và lặp điểm bất động.
class PolicyEvaluator:
    # Khởi tạo đối tượng MDP tham chiếu.
    def __init__(self, mdp):
        self.mdp = mdp

    # Giải trực tiếp hệ tuyến tính (I - gamma * P^pi) V = R^pi.
    def evaluate_exact(self, policy):
        policy = np.asarray(policy, dtype=float)
        P_pi = np.einsum("sa,sat->st", policy, self.mdp.P)
        R_pi = np.sum(policy * self.mdp.expected_reward(), axis=1)
        return np.linalg.solve(np.eye(self.mdp.n_states) - self.mdp.gamma * P_pi, R_pi)

    # Đánh giá chính sách bằng lặp Banach V_{k+1} = T^pi V_k tới ngưỡng tol.
    def evaluate_iterative(self, policy, tol=1e-8, max_iters=5000):
        V = np.zeros(self.mdp.n_states, dtype=float)
        for _ in range(max_iters):
            V_new = self.mdp.bellman_expectation_backup(V, policy)
            if float(np.max(np.abs(V_new - V))) < tol:
                return V_new
            V = V_new
        return V


if __name__ == "__main__":
    P = np.array([[[0.2, 0.8], [0.7, 0.3]], [[0.6, 0.4], [0.1, 0.9]]])
    R = np.array([[[0.0, 1.0], [0.5, 0.0]], [[0.0, 2.0], [1.0, 3.0]]])
    mdp = MarkovDecisionProcess(2, 2, P, R, gamma=0.9)
    pi = np.array([[0.5, 0.5], [0.5, 0.5]])
    ev = PolicyEvaluator(mdp)
    print("Exact:", np.round(ev.evaluate_exact(pi), 4), "Iter:", np.round(ev.evaluate_iterative(pi), 4))
