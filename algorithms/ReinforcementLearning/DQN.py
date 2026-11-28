import numpy as np

# Mạng học tăng cường sâu Deep Q-Network (DQN) kết hợp Experience Replay và Target Network.
class DeepQNetwork:
    # Khởi tạo không gian trạng thái, hành động, bộ đệm kinh nghiệm Replay Buffer và mạng Q-Network.
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, epsilon=0.1, buffer_size=10000):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.buffer = []
        self.buffer_size = buffer_size

    # Chọn hành động bằng chính sách epsilon-greedy dựa trên giá trị dự đoán từ Q-Network.
    def act(self, state):
        # Hướng dẫn:
        # 1. Nếu ngẫu nhiên < epsilon: chọn hành động ngẫu nhiên.
        # 2. Ngược lại: truyền state qua Q-Network và chọn hành động có Q-value lớn nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm act tại đây")

    # Lưu bộ chuyển đổi kinh nghiệm (s, a, r, s', done) vào Replay Buffer.
    def remember(self, state, action, reward, next_state, done):
        # Hướng dẫn:
        # 1. Bổ sung tuple vào self.buffer.
        # 2. Nếu buffer vượt quá buffer_size, loại bỏ phần tử cũ nhất.
        raise NotImplementedError("Hãy tự cài đặt hàm remember tại đây")

    # Lấy mẫu ngẫu nhiên mini-batch từ Replay Buffer và tối ưu hóa hàm mất mát TD qua mạng Target Network.
    def replay(self, batch_size=32):
        # Hướng dẫn:
        # 1. Lấy mẫu ngẫu nhiên batch_size bước chuyển từ buffer.
        # 2. Tính Q_targets = reward + gamma * max(Target_Network(next_state)) * (1 - done).
        # 3. Tính loss = MSE(Q_Network(state, action), Q_targets).
        # 4. Cập nhật trọng số của Q-Network bằng Gradient Descent.
        # 5. Định kỳ đồng bộ trọng số sang Target Network.
        raise NotImplementedError("Hãy tự cài đặt hàm replay tại đây")


if __name__ == "__main__":
    dqn = DeepQNetwork(4, 2)
    print('DeepQNetwork initialized successfully.')
