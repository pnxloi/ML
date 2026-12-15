import numpy as np


# Thuật toán Lặp Giá trị (Value Iteration) áp dụng toán tử co Bellman tối ưu T* tìm V* và pi*.
class ValueIteration:
    # Khởi tạo hệ số chiết khấu gamma, ngưỡng dừng theta và số vòng lặp tối đa.
    def __init__(self, gamma=0.95, theta=1e-8, max_iters=5000):
        self.gamma = gamma
        self.theta = theta
        self.max_iters = max_iters
        self.V_ = None
        self.policy_ = None

    # Tìm hàm giá trị tối ưu V* và trích xuất chính sách tham lam pi*.
    def solve(self, P, R):
        P = np.asarray(P, dtype=float)
        R = np.asarray(R, dtype=float)
        n_states = P.shape[0]
        V = np.zeros(n_states, dtype=float)
        R_sa = np.sum(P * R, axis=2)

        for _ in range(self.max_iters):
            Q = R_sa + self.gamma * np.tensordot(P, V, axes=([2], [0]))
            V_new = np.max(Q, axis=1)
            if float(np.max(np.abs(V_new - V))) < self.theta:
                V = V_new
                break
            V = V_new

        Q = R_sa + self.gamma * np.tensordot(P, V, axes=([2], [0]))
        self.V_ = V
        self.policy_ = np.argmax(Q, axis=1)
        return self.V_, self.policy_


# Thuật toán Lặp Chính sách (Policy Iteration) luân phiên Đánh giá chính xác và Cải thiện tham lam.
class PolicyIteration:
    # Khởi tạo hệ số chiết khấu gamma và số vòng lặp tối đa.
    def __init__(self, gamma=0.95, max_iters=500):
        self.gamma = gamma
        self.max_iters = max_iters
        self.V_ = None
        self.policy_ = None

    # Giải phương trình Bellman kỳ vọng cho chính sách tất định hiện tại rồi cải thiện cho tới khi ổn định.
    def solve(self, P, R):
        P = np.asarray(P, dtype=float)
        R = np.asarray(R, dtype=float)
        n_states = P.shape[0]
        R_sa = np.sum(P * R, axis=2)
        policy = np.zeros(n_states, dtype=int)
        V = np.zeros(n_states, dtype=float)

        for _ in range(self.max_iters):
            s_idx = np.arange(n_states)
            P_pi = P[s_idx, policy]
            R_pi = R_sa[s_idx, policy]
            V = np.linalg.solve(np.eye(n_states) - self.gamma * P_pi, R_pi)
            Q = R_sa + self.gamma * np.tensordot(P, V, axes=([2], [0]))
            new_policy = np.argmax(Q, axis=1)
            if np.array_equal(new_policy, policy):
                break
            policy = new_policy

        self.V_ = V
        self.policy_ = policy
        return self.V_, self.policy_


if __name__ == "__main__":
    P = np.array([[[0.2, 0.8], [0.7, 0.3]], [[0.6, 0.4], [0.1, 0.9]]])
    R = np.array([[[0.0, 1.0], [0.5, 0.0]], [[0.0, 2.0], [1.0, 3.0]]])
    v1, p1 = ValueIteration(0.9).solve(P, R)
    v2, p2 = PolicyIteration(0.9).solve(P, R)
    print("VI == PI:", np.allclose(v1, v2, atol=1e-5), "policy:", p1)
