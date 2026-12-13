import numpy as np


# Mô hình Quá trình Quyết định Markov hữu hạn (Finite MDP) định nghĩa bộ 5 (S, A, P, R, gamma).
class MarkovDecisionProcess:
    # Khởi tạo số trạng thái, số hành động, tensor chuyển trạng thái P[s, a, s'], phần thưởng R[s, a, s'] và gamma.
    def __init__(self, n_states, n_actions, P, R, gamma=0.99):
        self.n_states = n_states
        self.n_actions = n_actions
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.gamma = gamma

    # Tính phần thưởng kỳ vọng tức thời R(s, a) = sum_{s'} P(s' | s, a) R(s, a, s').
    def expected_reward(self):
        # Hướng dẫn:
        # 1. Trả về np.sum(self.P * self.R, axis=2) có kích thước (n_states, n_actions).
        raise NotImplementedError("Hãy tự cài đặt hàm expected_reward tại đây")

    # Tính toán tử Bellman kỳ vọng (T^pi V)(s) cho một chính sách pi có kích thước (n_states, n_actions).
    def bellman_expectation_backup(self, V, policy):
        # Hướng dẫn:
        # 1. Tính Q(s, a) = R(s, a) + gamma * sum_{s'} P(s'|s, a) V(s').
        # 2. Trả về V_next(s) = sum_a policy(s, a) * Q(s, a).
        raise NotImplementedError("Hãy tự cài đặt hàm bellman_expectation_backup tại đây")


# Bộ đánh giá chính sách giải phương trình kỳ vọng Bellman theo cả dạng giải tích (I - gamma P^pi) V = R^pi và lặp.
class PolicyEvaluator:
    # Khởi tạo đối tượng MDP tham chiếu.
    def __init__(self, mdp):
        self.mdp = mdp

    # Giải trực tiếp hệ phương trình tuyến tính (I - gamma * P^pi) V^pi = R^pi bằng np.linalg.solve.
    def evaluate_exact(self, policy):
        # Hướng dẫn:
        # 1. Lập ma trận chuyển P_pi[s, s'] = sum_a policy[s, a] * P[s, a, s'] và vector phần thưởng R_pi[s].
        # 2. Giải hệ (np.eye(S) - gamma * P_pi) @ V = R_pi bằng np.linalg.solve và trả về V.
        raise NotImplementedError("Hãy tự cài đặt hàm evaluate_exact tại đây")

    # Đánh giá chính sách bằng lặp điểm bất động Banach V_{k+1} = T^pi V_k tới khi ||V_{k+1} - V_k||_inf < tol.
    def evaluate_iterative(self, policy, tol=1e-8, max_iters=10000):
        # Hướng dẫn:
        # 1. Khởi tạo V = zeros(n_states) và lặp mdp.bellman_expectation_backup(V, policy).
        # 2. Dừng khi max|V_new - V| < tol và trả về V.
        raise NotImplementedError("Hãy tự cài đặt hàm evaluate_iterative tại đây")


if __name__ == "__main__":
    P = np.zeros((2, 2, 2))
    R = np.zeros((2, 2, 2))
    mdp = MarkovDecisionProcess(2, 2, P, R)
    print(mdp, PolicyEvaluator(mdp))
