import numpy as np
from algorithms.base import BaseOptimizer


# Bộ cập nhật Gradient Descent cơ bản tuân thủ giao diện BaseOptimizer.
class GradientDescentOptimizer(BaseOptimizer):
    # Khởi tạo bước học cố định lr.
    def __init__(self, lr=0.01):
        self.lr = lr

    # Trừ đi lr * grads khỏi tham số hiện tại.
    def step(self, params, grads):
        return params - self.lr * grads


# Thuật toán Batch Gradient Descent tối ưu hàm mục tiêu sử dụng toàn bộ gradient.
class BatchGradientDescent:
    # Khởi tạo bước học, số vòng lặp tối đa và ngưỡng dừng theo chuẩn gradient.
    def __init__(self, lr=0.01, max_iters=1000, tol=1e-6):
        self.lr = lr
        self.max_iters = max_iters
        self.tol = tol
        self.loss_history_ = []

    # Tìm điểm cực tiểu của loss_fn sử dụng đạo hàm grad_fn từ theta_init.
    def minimize(self, theta_init, loss_fn, grad_fn):
        theta = np.array(theta_init, dtype=float, copy=True)
        self.loss_history_ = []
        for _ in range(self.max_iters):
            self.loss_history_.append(float(loss_fn(theta)))
            g = np.asarray(grad_fn(theta), dtype=float)
            if np.linalg.norm(g) < self.tol:
                break
            theta = theta - self.lr * g
        return theta


# Thuật toán Stochastic Gradient Descent với lịch suy giảm bước học Robbins-Monro.
class StochasticGradientDescent:
    # Khởi tạo bước học ban đầu, hệ số suy giảm, số epoch và seed ngẫu nhiên.
    def __init__(self, lr=0.01, decay=0.0, epochs=50, random_state=None):
        self.lr = lr
        self.decay = decay
        self.epochs = epochs
        self.random_state = random_state
        self.loss_history_ = []

    # Cập nhật tham số theo từng mẫu ngẫu nhiên ở mỗi epoch.
    def minimize(self, theta_init, X, y, sample_grad_fn, loss_fn=None):
        theta = np.array(theta_init, dtype=float, copy=True)
        rng = np.random.default_rng(self.random_state)
        self.loss_history_ = []
        t = 0
        for _ in range(self.epochs):
            for idx in rng.permutation(X.shape[0]):
                t += 1
                lr_t = self.lr / (1.0 + self.decay * t)
                theta = theta - lr_t * np.asarray(sample_grad_fn(theta, X[idx], y[idx]), dtype=float)
            if loss_fn is not None:
                self.loss_history_.append(float(loss_fn(theta)))
        return theta


# Thuật toán Mini-Batch Gradient Descent cập nhật tham số theo từng lô mẫu ngẫu nhiên.
class MiniBatchGradientDescent:
    # Khởi tạo bước học, kích thước lô, số epoch và seed ngẫu nhiên.
    def __init__(self, lr=0.01, batch_size=32, epochs=50, random_state=None):
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state
        self.loss_history_ = []

    # Chia ngẫu nhiên tập dữ liệu thành các mini-batch để tối ưu tham số.
    def minimize(self, theta_init, X, y, batch_grad_fn, loss_fn=None):
        theta = np.array(theta_init, dtype=float, copy=True)
        rng = np.random.default_rng(self.random_state)
        self.loss_history_ = []
        n = X.shape[0]
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = perm[start : start + self.batch_size]
                g = np.asarray(batch_grad_fn(theta, X[batch], y[batch]), dtype=float)
                theta = theta - self.lr * g
            if loss_fn is not None:
                self.loss_history_.append(float(loss_fn(theta)))
        return theta


if __name__ == "__main__":
    opt = BatchGradientDescent(lr=0.1, max_iters=200)
    res = opt.minimize([5.0, -3.0], lambda w: float(np.sum(w ** 2)), lambda w: 2.0 * w)
    print("BatchGD minimum:", np.round(res, 5))
