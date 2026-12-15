import numpy as np
from algorithms.base import BaseOptimizer


# Bộ tối ưu Quán tính hỗ trợ Polyak Heavy-Ball và Nesterov Accelerated Gradient (NAG).
class MomentumOptimizer(BaseOptimizer):
    # Khởi tạo bước học, hệ số quán tính beta và cờ Nesterov.
    def __init__(self, lr=0.01, beta=0.9, nesterov=False):
        self.lr = lr
        self.beta = beta
        self.nesterov = nesterov
        self.v = None

    # Cập nhật tham số dựa trên vận tốc tích lũy quán tính.
    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params, dtype=float)
        self.v = self.beta * self.v + grads
        update = (self.beta * self.v + grads) if self.nesterov else self.v
        return params - self.lr * update


# Bộ tối ưu AdaGrad tự điều chỉnh bước học từng tọa độ theo tổng bình phương gradient.
class AdaGradOptimizer(BaseOptimizer):
    # Khởi tạo bước học toàn cục và hằng số ổn định eps.
    def __init__(self, lr=0.01, eps=1e-8):
        self.lr = lr
        self.eps = eps
        self.G = None

    # Cập nhật tham số tỷ lệ nghịch với căn bậc hai tổng bình phương gradient quá khứ.
    def step(self, params, grads):
        if self.G is None:
            self.G = np.zeros_like(params, dtype=float)
        self.G = self.G + grads ** 2
        return params - self.lr * grads / (np.sqrt(self.G) + self.eps)


# Bộ tối ưu RMSprop dùng trung bình trượt lũy thừa của bình phương gradient.
class RMSpropOptimizer(BaseOptimizer):
    # Khởi tạo bước học, hệ số suy giảm rho và hằng số eps.
    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        self.lr = lr
        self.rho = rho
        self.eps = eps
        self.s = None

    # Cập nhật tham số theo chuẩn hóa RMS trượt của gradient.
    def step(self, params, grads):
        if self.s is None:
            self.s = np.zeros_like(params, dtype=float)
        self.s = self.rho * self.s + (1.0 - self.rho) * (grads ** 2)
        return params - self.lr * grads / (np.sqrt(self.s) + self.eps)


# Bộ tối ưu Adam kết hợp moment bậc 1, moment bậc 2 và hiệu chỉnh sai lệch khởi tạo.
class AdamOptimizer(BaseOptimizer):
    # Khởi tạo bước học, các hệ số moment beta1, beta2 và hằng số eps.
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    # Cập nhật tham số theo ước lượng moment bậc 1 và bậc 2 đã hiệu chỉnh độ chệch.
    def step(self, params, grads):
        if self.m is None:
            self.m = np.zeros_like(params, dtype=float)
            self.v = np.zeros_like(params, dtype=float)
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grads ** 2)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# Bộ tối ưu AdamW tách rời suy giảm trọng số (Decoupled Weight Decay) khỏi bộ thích nghi Adam.
class AdamWOptimizer(AdamOptimizer):
    # Khởi tạo các siêu tham số Adam cùng hệ số suy giảm trọng số weight_decay.
    def __init__(self, lr=0.001, weight_decay=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr=lr, beta1=beta1, beta2=beta2, eps=eps)
        self.weight_decay = weight_decay

    # Áp dụng suy giảm trọng số trực tiếp rồi cộng bước cập nhật Adam.
    def step(self, params, grads):
        decayed = params * (1.0 - self.lr * self.weight_decay)
        return super().step(decayed, grads)


if __name__ == "__main__":
    for opt in (MomentumOptimizer(0.1, nesterov=True), AdaGradOptimizer(0.5), RMSpropOptimizer(0.1), AdamOptimizer(0.1), AdamWOptimizer(0.1)):
        w = np.array([3.0, -4.0])
        for _ in range(150):
            w = opt.step(w, 2.0 * w)
        print(opt.__class__.__name__, np.round(w, 4))
