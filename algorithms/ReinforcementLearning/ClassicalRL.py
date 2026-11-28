import numpy as np

# Mô hình hóa quá trình quyết định Markov (MDP) gồm tập trạng thái S, hành động A, xác suất chuyển P và phần thưởng R.
class MarkovDecisionProcess:
    # Khởi tạo số trạng thái, số hành động, ma trận xác suất chuyển, phần thưởng và hệ số chiết khấu gamma.
    def __init__(self, n_states, n_actions, transition_probs, rewards, gamma=0.99):
        self.n_states = n_states
        self.n_actions = n_actions
        self.P = transition_probs
        self.R = rewards
        self.gamma = gamma

    # Trả về xác suất P(s' | s, a) chuyển sang trạng thái kế tiếp.
    def get_transition_prob(self, state, action, next_state):
        # Hướng dẫn:
        # 1. Tra cứu ma trận xác suất self.P[state, action, next_state].
        # 2. Trả về giá trị xác suất.
        raise NotImplementedError("Hãy tự cài đặt hàm get_transition_prob tại đây")

    # Trả về phần thưởng nhận được R(s, a, s').
    def get_reward(self, state, action, next_state):
        # Hướng dẫn:
        # 1. Tra cứu giá trị từ self.R[state, action, next_state].
        # 2. Trả về phần thưởng.
        raise NotImplementedError("Hãy tự cài đặt hàm get_reward tại đây")


if __name__ == "__main__":
    mdp = MarkovDecisionProcess(4, 2, None, None)
    print('MarkovDecisionProcess initialized successfully.')
