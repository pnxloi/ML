import numpy as np

# Thuật toán học tăng cường On-Policy SARSA cập nhật giá trị dựa trên hành động thực tế tiếp theo (State-Action-Reward-State-Action).
class SARSA:
    # Khởi tạo số trạng thái, hành động, tham số học và ma trận Q-Table.
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99, epsilon=0.1):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((n_states, n_actions))

    # Lựa chọn hành động bằng chiến lược epsilon-greedy.
    def choose_action(self, state):
        # Hướng dẫn:
        # 1. Khám phá ngẫu nhiên với xác suất epsilon.
        # 2. Khai thác argmax Q(state, a) với xác suất (1 - epsilon).
        raise NotImplementedError("Hãy tự cài đặt hàm choose_action tại đây")

    # Cập nhật Q-Table dựa trên hành động tiếp theo thực tế next_action: Q(s, a) += lr * [R + gamma * Q(s', a') - Q(s, a)].
    def update(self, state, action, reward, next_state, next_action, done):
        # Hướng dẫn:
        # 1. Tính TD Target = reward nếu done ngược lại reward + gamma * self.Q[next_state, next_action].
        # 2. Cập nhật self.Q[state, action] += lr * (TD Target - self.Q[state, action]).
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


if __name__ == "__main__":
    sarsa = SARSA(16, 4)
    print('SARSA initialized successfully.')
