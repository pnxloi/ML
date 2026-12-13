import numpy as np


# Bộ đệm hồi tưởng kinh nghiệm (Experience Replay Buffer) phá vỡ tương quan thời gian giữa các chuyển trạng thái.
class ReplayBuffer:
    # Khởi tạo sức chứa tối đa capacity (bộ đệm vòng ring buffer) và chiều trạng thái state_dim.
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.state_dim = state_dim
        self.ptr_ = 0
        self.size_ = 0
        self.states_ = np.zeros((capacity, state_dim), dtype=float)
        self.actions_ = np.zeros(capacity, dtype=int)
        self.rewards_ = np.zeros(capacity, dtype=float)
        self.next_states_ = np.zeros((capacity, state_dim), dtype=float)
        self.dones_ = np.zeros(capacity, dtype=float)

    # Lưu một chuyển trạng thái (s, a, r, s', done) vào bộ đệm vòng.
    def push(self, state, action, reward, next_state, done):
        # Hướng dẫn:
        # 1. Ghi vào vị trí self.ptr_, tăng ptr_ = (ptr_ + 1) % capacity và cập nhật size_ = min(size_ + 1, capacity).
        raise NotImplementedError("Hãy tự cài đặt hàm push tại đây")

    # Lấy mẫu ngẫu nhiên đều một mini-batch kích thước batch_size từ bộ đệm.
    def sample(self, batch_size, rng=None):
        # Hướng dẫn:
        # 1. Rút batch_size chỉ số ngẫu nhiên trong [0, self.size_) và trả về tuple (s, a, r, s', done).
        raise NotImplementedError("Hãy tự cài đặt hàm sample tại đây")


# Mạng Deep Q-Network (DQN) giải bài toán xấp xỉ hàm Q với Experience Replay, Target Network và Double DQN tùy chọn.
class DeepQNetwork:
    # Khởi tạo kích thước trạng thái/hành động, gamma, tốc độ học, chu kỳ đồng bộ Target Network và cờ Double DQN.
    def __init__(self, state_dim, n_actions, hidden_dim=64, gamma=0.99, lr=1e-3, target_update_freq=100, double_dqn=True):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.lr = lr
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        self.online_params_ = {}
        self.target_params_ = {}
        self.step_count_ = 0

    # Lan truyền xuôi mạng MLP ước lượng vector Q(s, :) cho tất cả hành động.
    def predict_q(self, states, params):
        # Hướng dẫn:
        # 1. Tính đầu ra Q(s, a) kích thước (batch_size, n_actions) từ bộ trọng số params.
        raise NotImplementedError("Hãy tự cài đặt hàm predict_q tại đây")

    # Sao chép trọng số từ mạng online sang mạng target (Hard Update hoặc Polyak Soft Update tau).
    def sync_target_network(self, tau=1.0):
        # Hướng dẫn:
        # 1. Với mỗi khóa k trong online_params_: target[k] = tau * online[k] + (1 - tau) * target[k].
        raise NotImplementedError("Hãy tự cài đặt hàm sync_target_network tại đây")

    # Thực hiện một bước huấn luyện TD (Huber/MSE Loss) trên mini-batch rút từ ReplayBuffer.
    def train_step(self, batch):
        # Hướng dẫn:
        # 1. Giải nén (s, a, r, s_next, done); tính q_pred = predict_q(s, online)[range(B), a].
        # 2. Tính target y:
        #    - Standard DQN: r + gamma * (1 - done) * max_{a'} Q_target(s_next, a').
        #    - Double DQN: chọn a* = argmax_a Q_online(s_next, a), rồi lấy Q_target(s_next, a*) giảm maximization bias.
        # 3. Tính đạo hàm Huber/MSE loss theo online_params_, cập nhật trọng số và đồng bộ target mỗi target_update_freq bước.
        raise NotImplementedError("Hãy tự cài đặt hàm train_step tại đây")


if __name__ == "__main__":
    print(ReplayBuffer(100, 4), DeepQNetwork(4, 2))
