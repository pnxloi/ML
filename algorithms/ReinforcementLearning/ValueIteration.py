import numpy as np

# Thuật toán quy hoạch động Value Iteration tìm hàm giá trị tối ưu V* thông qua phương trình Bellman Optimality.
class ValueIteration:
    # Khởi tạo môi trường MDP và ngưỡng dừng sai số Bellman epsilon.
    def __init__(self, mdp, epsilon=1e-6):
        self.mdp = mdp
        self.epsilon = epsilon
        self.V = np.zeros(mdp.n_states)
        self.policy = np.zeros(mdp.n_states, dtype=int)

    # Lặp cập nhật hàm giá trị V(s) = max_a sum(P * (R + gamma * V)) cho đến khi hội tụ.
    def iterate(self):
        # Hướng dẫn:
        # 1. Lặp qua các bước cập nhật hàm giá trị:
        #    a. Với mỗi trạng thái s, tính Q(s, a) cho mọi hành động a.
        #    b. Cập nhật V_new(s) = max_a Q(s, a).
        #    c. Dừng lại khi max |V_new - V| < epsilon.
        # 2. Trích xuất chính sách tối ưu: policy(s) = argmax_a Q(s, a).
        # 3. Trả về hàm giá trị tối ưu V và chính sách tối ưu policy.
        raise NotImplementedError("Hãy tự cài đặt hàm iterate tại đây")


if __name__ == "__main__":
    vi = ValueIteration(None)
    print('ValueIteration initialized successfully.')
