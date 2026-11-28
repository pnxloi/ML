import numpy as np

# Máy Boltzmann Hạn chế (RBM) mô hình hóa phân phối năng lượng nhị phân bằng Contrastive Divergence.
class RestrictedBoltzmannMachine:
    # Khởi tạo số nơ-ron quan sát n_visible, số nơ-ron ẩn n_hidden và tốc độ học.
    def __init__(self, n_visible, n_hidden, lr=0.1):
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.lr = lr
        self.W = np.random.randn(n_visible, n_hidden) * 0.1
        self.a = np.zeros(n_visible)
        self.b = np.zeros(n_hidden)

    # Lấy mẫu xác suất trạng thái tầng ẩn dựa trên tầng quan sát: P(h_j = 1 | v) = sigmoid(v @ W + b).
    def sample_h(self, v):
        # Hướng dẫn:
        # 1. Tính xác suất p_h = sigmoid(v @ self.W + self.b).
        # 2. Lấy mẫu nhị phân từ phân phối Bernoulli(p_h).
        # 3. Trả về xác suất và mẫu nhị phân.
        raise NotImplementedError("Hãy tự cài đặt hàm sample_h tại đây")

    # Lấy mẫu xác suất tái tạo tầng quan sát dựa trên tầng ẩn: P(v_i = 1 | h) = sigmoid(h @ W^T + a).
    def sample_v(self, h):
        # Hướng dẫn:
        # 1. Tính xác suất p_v = sigmoid(h @ self.W.T + self.a).
        # 2. Lấy mẫu nhị phân từ phân phối Bernoulli(p_v).
        # 3. Trả về xác suất và mẫu tái tạo.
        raise NotImplementedError("Hãy tự cài đặt hàm sample_v tại đây")

    # Huấn luyện RBM bằng thuật toán Contrastive Divergence k-bước (CD-k).
    def fit(self, X, epochs=50, k=1):
        # Hướng dẫn:
        # 1. Với từng batch quan sát v_0:
        #    a. Positive phase: tính h_0 từ v_0, tích cực kỳ vọng v_0.T @ p(h_0).
        #    b. Negative phase: lấy mẫu xen kẽ Gibbs k bước qua lại giữa v và h để thu được v_k, h_k.
        #    c. Cập nhật trọng số: W += lr * (v_0.T @ p(h_0) - v_k.T @ p(h_k)).
        #    d. Cập nhật bias a và b tương ứng.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    rbm = RestrictedBoltzmannMachine(6, 2)
    print('RestrictedBoltzmannMachine initialized successfully.')
