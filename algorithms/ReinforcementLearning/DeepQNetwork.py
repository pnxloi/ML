import copy
import numpy as np
from algorithms.Deeplearning.FeedforwardAndBackprop import ActivationLayer, DenseLayer


# Bộ đệm vòng Experience Replay lưu và lấy mẫu ngẫu nhiên các chuyển trạng thái phá vỡ tương quan thời gian.
class ReplayBuffer:
    # Khởi tạo sức chứa tối đa capacity và chiều vector trạng thái state_dim.
    def __init__(self, capacity, state_dim, random_state=None):
        self.capacity = capacity
        self.rng = np.random.default_rng(random_state)
        self.ptr_ = 0
        self.size_ = 0
        self.states_ = np.zeros((capacity, state_dim), dtype=float)
        self.actions_ = np.zeros(capacity, dtype=int)
        self.rewards_ = np.zeros(capacity, dtype=float)
        self.next_states_ = np.zeros((capacity, state_dim), dtype=float)
        self.dones_ = np.zeros(capacity, dtype=float)

    # Thêm một chuyển trạng thái (s, a, r, s', done) vào bộ đệm vòng.
    def push(self, state, action, reward, next_state, done):
        i = self.ptr_
        self.states_[i] = state
        self.actions_[i] = int(action)
        self.rewards_[i] = float(reward)
        self.next_states_[i] = next_state
        self.dones_[i] = float(done)
        self.ptr_ = (self.ptr_ + 1) % self.capacity
        self.size_ = min(self.size_ + 1, self.capacity)

    # Lấy mẫu ngẫu nhiên một mini-batch kích thước batch_size.
    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size_, size=min(batch_size, self.size_))
        return self.states_[idx], self.actions_[idx], self.rewards_[idx], self.next_states_[idx], self.dones_[idx]


# Mạng Deep Q-Network (DQN / Double DQN) sử dụng mạng online, mạng target và Huber/MSE TD Loss.
class DeepQNetwork:
    # Khởi tạo kiến trúc MLP, hệ số gamma, tốc độ học, chu kỳ đồng bộ Target Network và cờ Double DQN.
    def __init__(self, state_dim, n_actions, hidden_dim=32, gamma=0.95, lr=1e-2, target_update_freq=20, double_dqn=True, random_state=None):
        self.n_actions = n_actions
        self.gamma = gamma
        self.lr = lr
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        self.step_count_ = 0
        self.online_net_ = [
            DenseLayer(state_dim, hidden_dim, random_state=random_state),
            ActivationLayer("relu"),
            DenseLayer(hidden_dim, n_actions, random_state=None if random_state is None else random_state + 1),
        ]
        self.target_net_ = copy.deepcopy(self.online_net_)

    # Truyền xuôi qua mạng MLP trả về ma trận Q(s, a).
    @staticmethod
    def _forward(net, states):
        out = np.asarray(states, dtype=float)
        for layer in net:
            out = layer.forward(out)
        return out

    # Dự đoán vector Q(s, :) từ mạng online.
    def predict_q(self, states):
        return self._forward(self.online_net_, states)

    # Đồng bộ trọng số từ mạng online sang mạng target (Hard Update tau=1.0 hoặc Polyak Soft Update).
    def sync_target_network(self, tau=1.0):
        for on_l, tg_l in zip(self.online_net_, self.target_net_):
            for (p_on, _), (p_tg, _) in zip(on_l.params_and_grads(), tg_l.params_and_grads()):
                p_tg[:] = tau * p_on + (1.0 - tau) * p_tg

    # Thực hiện một bước huấn luyện TD Loss trên mini-batch rút từ ReplayBuffer và trả về giá trị loss.
    def train_step(self, batch):
        states, actions, rewards, next_states, dones = batch
        bs = states.shape[0]
        q_pred_all = self._forward(self.online_net_, states)
        q_next_target = self._forward(self.target_net_, next_states)

        if self.double_dqn:
            best_actions = np.argmax(self._forward(self.online_net_, next_states), axis=1)
            next_q = q_next_target[np.arange(bs), best_actions]
        else:
            next_q = np.max(q_next_target, axis=1)

        targets = rewards + self.gamma * (1.0 - dones) * next_q
        td_err = q_pred_all[np.arange(bs), actions] - targets
        loss = float(0.5 * np.mean(td_err ** 2))

        grad = np.zeros_like(q_pred_all)
        grad[np.arange(bs), actions] = np.clip(td_err, -1.0, 1.0) / bs
        for layer in reversed(self.online_net_):
            grad = layer.backward(grad)
        for layer in self.online_net_:
            for p, g in layer.params_and_grads():
                p -= self.lr * g

        self.step_count_ += 1
        if self.step_count_ % self.target_update_freq == 0:
            self.sync_target_network(tau=1.0)
        return loss


if __name__ == "__main__":
    buf = ReplayBuffer(50, 3, random_state=0)
    for i in range(20):
        buf.push([i * 0.1, 0.0, 1.0], i % 2, 1.0, [(i + 1) * 0.1, 0.0, 1.0], i == 19)
    dqn = DeepQNetwork(3, 2, random_state=0)
    l0 = dqn.train_step(buf.sample(16))
    for _ in range(30):
        l1 = dqn.train_step(buf.sample(16))
    print("DQN TD loss:", round(l0, 4), "->", round(l1, 4))
