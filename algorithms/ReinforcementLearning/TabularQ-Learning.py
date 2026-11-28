import numpy as np

# Thuật toán học tăng cường Off-Policy Q-Learning cập nhật bảng giá trị hành động Q-Table.
class TabularQLearning:
    # Khởi tạo số trạng thái, số hành động, tốc độ học lr, hệ số chiết khấu gamma và tỷ lệ khám phá epsilon.
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99, epsilon=0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((n_states, n_actions))

    # Chọn hành động theo chiến lược epsilon-greedy (khám phá ngẫu nhiên hoặc khai thác giá trị lớn nhất).
    def choose_action(self, state):
        # Hướng dẫn:
        # 1. Sinh số ngẫu nhiên r in [0, 1].
        # 2. Nếu r < self.epsilon: chọn hành động ngẫu nhiên (Exploration).
        # 3. Ngược lại: chọn hành động có Q(state, a) lớn nhất (Exploitation).
        raise NotImplementedError("Hãy tự cài đặt hàm choose_action tại đây")

    # Cập nhật giá trị Q-Table theo phương trình sai phân thời gian Temporal Difference (TD): Q(s, a) += lr * [R + gamma * max_a' Q(s', a') - Q(s, a)].
    def update(self, state, action, reward, next_state, done):
        # Hướng dẫn:
        # 1. Tính mục tiêu TD Target = reward nếu done ngược lại reward + gamma * max(self.Q[next_state]).
        # 2. Tính sai số TD Error = TD Target - self.Q[state, action].
        # 3. Cập nhật self.Q[state, action] += self.lr * TD Error.
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


if __name__ == "__main__":
    q_learn = TabularQLearning(16, 4)
    print('TabularQLearning initialized successfully.')
