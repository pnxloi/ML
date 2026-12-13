import numpy as np


# Thuật toán Lặp Giá trị (Value Iteration) áp dụng toán tử co Bellman tối ưu T* cho tới khi hội tụ V*.
class ValueIteration:
    # Khởi tạo hệ số chiết khấu gamma, ngưỡng dừng theta và số vòng lặp tối đa.
    def __init__(self, gamma=0.99, theta=1e-8, max_iters=10000):
        self.gamma = gamma
        self.theta = theta
        self.max_iters = max_iters
        self.V_ = None
        self.policy_ = None

    # Tìm hàm giá trị tối ưu V* và trích xuất chính sách tham lam pi*(s) = argmax_a Q*(s, a).
    def solve(self, P, R):
        # Hướng dẫn:
        # 1. Khởi tạo V = np.zeros(n_states).
        # 2. Lặp: tính Q(s, a) = sum_{s'} P[s, a, s'] * (R[s, a, s'] + gamma * V[s']) và V_new = np.max(Q, axis=1).
        # 3. Kiểm tra delta = max|V_new - V| < self.theta (hoặc ngưỡng đảm bảo sai số tối ưu theta*(1-gamma)/(2*gamma)).
        # 4. Suy ra chính sách tất định tối ưu policy_ = np.argmax(Q, axis=1) và trả về (V_, policy_).
        raise NotImplementedError("Hãy tự cài đặt hàm solve tại đây")


# Thuật toán Lặp Chính sách (Policy Iteration) luân phiên Đánh giá Chính sách và Cải thiện Chính sách tham lam.
class PolicyIteration:
    # Khởi tạo hệ số chiết khấu gamma, ngưỡng đánh giá theta và số vòng lặp tối đa.
    def __init__(self, gamma=0.99, theta=1e-8, max_iters=1000):
        self.gamma = gamma
        self.theta = theta
        self.max_iters = max_iters
        self.V_ = None
        self.policy_ = None

    # Bước Policy Evaluation: tính V^pi cho chính sách tất định hiện tại policy.
    def _policy_evaluation(self, P, R, policy):
        # Hướng dẫn:
        # 1. Giải trực tiếp (I - gamma * P_pi) V = R_pi hoặc lặp phương trình Bellman kỳ vọng tới khi sai số < theta.
        raise NotImplementedError("Hãy tự cài đặt hàm _policy_evaluation tại đây")

    # Bước Policy Improvement: cập nhật tham lam pi_new(s) = argmax_a Q^pi(s, a) và kiểm tra tính ổn định.
    def solve(self, P, R):
        # Hướng dẫn:
        # 1. Khởi tạo chính sách tất định ngẫu nhiên (hoặc toàn 0) độ dài n_states.
        # 2. Lặp: gọi _policy_evaluation lấy V, tính Q(s, a) và policy_new = np.argmax(Q, axis=1).
        # 3. Nếu np.array_equal(policy_new, policy): chính sách đã tối ưu theo Định lý Policy Improvement -> dừng và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm solve tại đây")


if __name__ == "__main__":
    print(ValueIteration(), PolicyIteration())
