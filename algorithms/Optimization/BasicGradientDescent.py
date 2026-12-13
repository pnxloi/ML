import numpy as np


# Thuật toán Batch Gradient Descent cập nhật tham số dựa trên toàn bộ gradient tập dữ liệu.
class BatchGradientDescent:
    # Khởi tạo bước học lr, số vòng lặp tối đa và ngưỡng dừng theo chuẩn gradient.
    def __init__(self, lr=0.01, max_iters=1000, tol=1e-6):
        self.lr = lr
        self.max_iters = max_iters
        self.tol = tol
        self.loss_history_ = []

    # Tối ưu hóa hàm mục tiêu loss_fn(theta) với đạo hàm grad_fn(theta) từ điểm khởi tạo theta_init.
    def minimize(self, theta_init, loss_fn, grad_fn):
        # Hướng dẫn:
        # 1. Khởi tạo theta = np.array(theta_init, dtype=float, copy=True).
        # 2. Lặp t = 1..self.max_iters:
        #    a. Tính g = grad_fn(theta) và lưu loss_fn(theta) vào self.loss_history_.
        #    b. Nếu np.linalg.norm(g) < self.tol: dừng sớm.
        #    c. Cập nhật theta = theta - self.lr * g.
        # 3. Trả về theta tối ưu.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


# Thuật toán Stochastic Gradient Descent (SGD) với lịch giảm bước học Robbins-Monro.
class StochasticGradientDescent:
    # Khởi tạo bước học ban đầu, hệ số suy giảm decay, số epoch và seed ngẫu nhiên.
    def __init__(self, lr=0.01, decay=0.0, epochs=50, random_state=None):
        self.lr = lr
        self.decay = decay
        self.epochs = epochs
        self.random_state = random_state
        self.loss_history_ = []

    # Cập nhật tham số theo từng mẫu ngẫu nhiên với lịch lr_t = lr / (1 + decay * t).
    def minimize(self, theta_init, X, y, sample_grad_fn, loss_fn=None):
        # Hướng dẫn:
        # 1. Khởi tạo theta và bộ sinh ngẫu nhiên rng = np.random.default_rng(self.random_state).
        # 2. Với mỗi epoch, xáo trộn ngẫu nhiên chỉ số 0..N-1.
        # 3. Với mỗi mẫu i, tính bước học hiện tại lr_t và g_i = sample_grad_fn(theta, X[i], y[i]).
        # 4. Cập nhật theta -= lr_t * g_i; ghi lại loss cuối mỗi epoch nếu loss_fn được cung cấp.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


# Thuật toán Mini-Batch Gradient Descent cân bằng giữa độ nhiễu gradient và vector hóa NumPy.
class MiniBatchGradientDescent:
    # Khởi tạo bước học, kích thước mini-batch, số epoch và seed ngẫu nhiên.
    def __init__(self, lr=0.01, batch_size=32, epochs=50, random_state=None):
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.loss_history_ = []

    # Chia tập dữ liệu thành các mini-batch ngẫu nhiên ở mỗi epoch để cập nhật tham số.
    def minimize(self, theta_init, X, y, batch_grad_fn, loss_fn=None):
        # Hướng dẫn:
        # 1. Khởi tạo theta và xáo trộn chỉ số mẫu ở đầu mỗi epoch.
        # 2. Duyệt từng lát cắt [start : start + batch_size], tính g_B = batch_grad_fn(theta, X_b, y_b).
        # 3. Cập nhật theta -= self.lr * g_B.
        # 4. Ghi nhận giá trị loss và trả về theta sau khi hoàn tất.
        raise NotImplementedError("Hãy tự cài đặt hàm minimize tại đây")


if __name__ == "__main__":
    print(BatchGradientDescent(), StochasticGradientDescent(), MiniBatchGradientDescent())
