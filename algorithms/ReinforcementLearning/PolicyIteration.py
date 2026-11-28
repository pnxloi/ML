import numpy as np

# Thuật toán Policy Iteration xen kẽ giữa đánh giá chính sách (Policy Evaluation) và cải tiến chính sách (Policy Improvement).
class PolicyIteration:
    # Khởi tạo môi trường MDP và chính sách ban đầu.
    def __init__(self, mdp):
        self.mdp = mdp
        self.V = np.zeros(mdp.n_states)
        self.policy = np.zeros(mdp.n_states, dtype=int)

    # Đánh giá chính sách hiện tại để tìm hàm giá trị V_pi bằng cách giải phương trình Bellman tuyến tính.
    def evaluate_policy(self, tol=1e-6):
        # Hướng dẫn:
        # 1. Lặp cập nhật V(s) theo chính sách cố định policy cho đến khi hội tụ dưới tol.
        # 2. Cập nhật self.V.
        raise NotImplementedError("Hãy tự cài đặt hàm evaluate_policy tại đây")

    # Cải tiến tham lam chính sách: policy_new(s) = argmax_a sum(P * (R + gamma * V)).
    def improve_policy(self):
        # Hướng dẫn:
        # 1. Với mỗi trạng thái s, tìm hành động a tối đa hóa giá trị kỳ vọng.
        # 2. Cập nhật policy(s) = a.
        # 3. Kiểm tra xem chính sách có thay đổi không (policy_stable).
        raise NotImplementedError("Hãy tự cài đặt hàm improve_policy tại đây")

    # Thực hiện chu trình Policy Iteration cho đến khi chính sách ổn định hoàn toàn.
    def iterate(self):
        # Hướng dẫn:
        # 1. Lặp:
        #    a. self.evaluate_policy().
        #    b. policy_stable = self.improve_policy().
        #    c. Nếu policy_stable == True: dừng lặp.
        # 2. Trả về chính sách tối ưu và hàm giá trị.
        raise NotImplementedError("Hãy tự cài đặt hàm iterate tại đây")


if __name__ == "__main__":
    pi = PolicyIteration(None)
    print('PolicyIteration initialized successfully.')
