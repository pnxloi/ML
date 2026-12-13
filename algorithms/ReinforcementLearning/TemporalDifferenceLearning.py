import numpy as np


# Thuật toán Tabular Q-Learning (Off-Policy TD Control) cập nhật Q hướng về mục tiêu tối ưu max_{a'} Q(s', a').
class TabularQLearning:
    # Khởi tạo số trạng thái/hành động, bước học alpha, hệ số chiết khấu gamma và lịch khám phá epsilon-greedy.
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, random_state=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.random_state = random_state
        self.Q_ = np.zeros((n_states, n_actions))

    # Chọn hành động theo chính sách epsilon-greedy (khám phá ngẫu nhiên với xác suất epsilon, ngược lại argmax).
    def select_action(self, state, rng=None):
        # Hướng dẫn:
        # 1. Với xác suất self.epsilon chọn hành động ngẫu nhiên đều trong 0..n_actions-1.
        # 2. Ngược lại phá hòa ngẫu nhiên giữa các hành động đạt np.max(self.Q_[state]).
        raise NotImplementedError("Hãy tự cài đặt hàm select_action tại đây")

    # Cập nhật bảng Q theo sai số TD off-policy: Q(s, a) += alpha * [r + gamma * max_a' Q(s', a') * (1 - done) - Q(s, a)].
    def update(self, state, action, reward, next_state, done):
        # Hướng dẫn:
        # 1. Tính td_target = reward + (0.0 if done else self.gamma * np.max(self.Q_[next_state])).
        # 2. Tính td_error = td_target - self.Q_[state, action] và cập nhật self.Q_[state, action] += self.alpha * td_error.
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


# Thuật toán SARSA (On-Policy TD Control) cập nhật Q theo đúng hành động kế tiếp a' được chọn bởi chính sách hiện tại.
class SARSA:
    # Khởi tạo số trạng thái/hành động, bước học alpha, gamma và xác suất khám phá epsilon.
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, random_state=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.random_state = random_state
        self.Q_ = np.zeros((n_states, n_actions))

    # Chọn hành động theo chính sách epsilon-greedy đang được đánh giá và cải thiện.
    def select_action(self, state, rng=None):
        # Hướng dẫn:
        # 1. Chọn ngẫu nhiên với xác suất epsilon, ngược lại chọn argmax Q_[state].
        raise NotImplementedError("Hãy tự cài đặt hàm select_action tại đây")

    # Cập nhật bảng Q từ bộ ngũ (s, a, r, s', a'): Q(s, a) += alpha * [r + gamma * Q(s', a') * (1 - done) - Q(s, a)].
    def update(self, state, action, reward, next_state, next_action, done):
        # Hướng dẫn:
        # 1. Tính td_target = reward + (0.0 if done else self.gamma * self.Q_[next_state, next_action]).
        # 2. Cập nhật self.Q_[state, action] += self.alpha * (td_target - self.Q_[state, action]).
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


if __name__ == "__main__":
    print(TabularQLearning(10, 4), SARSA(10, 4))
