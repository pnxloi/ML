import numpy as np


# Lớp nền dùng chung bảng Q và cơ chế chọn hành động epsilon-greedy cho các thuật toán TD dạng bảng.
class _BaseTabularTD:
    # Khởi tạo số trạng thái/hành động, tốc độ học alpha, chiết khấu gamma, epsilon và seed.
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95, epsilon=0.1, random_state=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(random_state)
        self.Q_ = np.zeros((n_states, n_actions), dtype=float)

    # Chọn hành động theo chính sách epsilon-greedy (phá hòa ngẫu nhiên giữa các hành động cực đại).
    def select_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q_s = self.Q_[state]
        best = np.flatnonzero(q_s == np.max(q_s))
        return int(self.rng.choice(best))


# Thuật toán Tabular Q-Learning (Off-Policy TD Control) cập nhật về mục tiêu tối ưu max_{a'} Q(s', a').
class TabularQLearning(_BaseTabularTD):
    # Cập nhật bảng Q theo sai số TD off-policy cho chuyển trạng thái (s, a, r, s', done).
    def update(self, state, action, reward, next_state, done):
        target = reward if done else reward + self.gamma * float(np.max(self.Q_[next_state]))
        self.Q_[state, action] += self.alpha * (target - self.Q_[state, action])
        return self.Q_[state, action]


# Thuật toán SARSA (On-Policy TD Control) cập nhật theo đúng hành động kế tiếp a' của chính sách hiện tại.
class SARSA(_BaseTabularTD):
    # Cập nhật bảng Q từ bộ ngũ (s, a, r, s', a', done).
    def update(self, state, action, reward, next_state, next_action, done):
        target = reward if done else reward + self.gamma * float(self.Q_[next_state, next_action])
        self.Q_[state, action] += self.alpha * (target - self.Q_[state, action])
        return self.Q_[state, action]


if __name__ == "__main__":
    ql = TabularQLearning(4, 2, random_state=0)
    sr = SARSA(4, 2, random_state=0)
    for _ in range(50):
        ql.update(0, 1, 0.0, 1, False)
        ql.update(1, 1, 1.0, 2, True)
        sr.update(0, 1, 0.0, 1, 1, False)
        sr.update(1, 1, 1.0, 2, 0, True)
    print("Q-Learning Q[0,1]:", round(float(ql.Q_[0, 1]), 3), "SARSA Q[0,1]:", round(float(sr.Q_[0, 1]), 3))
