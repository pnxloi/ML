import numpy as np


# Bộ tối ưu Gradient Descent có Quán tính (Polyak Heavy-Ball hoặc Nesterov Accelerated Gradient).
class MomentumOptimizer:
    # Khởi tạo bước học lr, hệ số quán tính beta và cờ kích hoạt Nesterov.
    def __init__(self, lr=0.01, beta=0.9, nesterov=False):
        self.lr = lr
        self.beta = beta
        self.nesterov = nesterov
        self.v = None

    # Cập nhật tham số bằng vận tốc quán tính (dùng dạng reformulation tương đương cho NAG).
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Khởi tạo self.v = np.zeros_like(params) nếu self.v is None.
        # 2. Lưu v_prev = self.v.copy(); cập nhật self.v = self.beta * self.v + grads.
        # 3. Nếu nesterov=False: params = params - self.lr * self.v.
        #    Nếu nesterov=True: params = params - self.lr * (self.beta * self.v + grads).
        # 4. Trả về params mới.
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


# Bộ tối ưu AdaGrad tích lũy bình phương gradient để tự điều chỉnh bước học từng tọa độ.
class AdaGradOptimizer:
    # Khởi tạo bước học toàn cục và hằng số ổn định eps.
    def __init__(self, lr=0.01, eps=1e-8):
        self.lr = lr
        self.eps = eps
        self.G = None

    # Cập nhật tham số với tỷ lệ nghịch căn bậc hai tổng bình phương gradient quá khứ.
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Khởi tạo self.G = np.zeros_like(params) nếu chưa có.
        # 2. Tích lũy self.G += grads ** 2.
        # 3. Trả về params - self.lr * grads / (np.sqrt(self.G) + self.eps).
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


# Bộ tối ưu RMSprop dùng trung bình trượt lũy thừa (EMA) khắc phục suy giảm bước học của AdaGrad.
class RMSpropOptimizer:
    # Khởi tạo bước học, hệ số suy giảm rho và hằng số eps.
    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        self.lr = lr
        self.rho = rho
        self.eps = eps
        self.s = None

    # Cập nhật tham số theo căn bậc hai trung bình trượt bình phương gradient.
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Khởi tạo self.s = np.zeros_like(params) nếu chưa có.
        # 2. Cập nhật self.s = self.rho * self.s + (1.0 - self.rho) * (grads ** 2).
        # 3. Trả về params - self.lr * grads / (np.sqrt(self.s) + self.eps).
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


# Bộ tối ưu Adam kết hợp moment bậc 1, moment bậc 2 và hiệu chỉnh độ chệch khởi tạo.
class AdamOptimizer:
    # Khởi tạo bước học, hệ số moment beta1, beta2 và hằng số ổn định eps.
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    # Cập nhật tham số theo ước lượng moment bậc 1 và bậc 2 đã hiệu chỉnh sai lệch.
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Khởi tạo self.m và self.v bằng 0 cùng kích thước params ở bước đầu.
        # 2. Tăng self.t += 1.
        # 3. Cập nhật m = beta1 * m + (1 - beta1) * grads và v = beta2 * v + (1 - beta2) * (grads ** 2).
        # 4. Hiệu chỉnh bias: m_hat = m / (1 - beta1 ** t), v_hat = v / (1 - beta2 ** t).
        # 5. Trả về params - lr * m_hat / (np.sqrt(v_hat) + eps).
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


# Bộ tối ưu AdamW tách rời suy giảm trọng số (Decoupled Weight Decay) khỏi bộ thích nghi Adam.
class AdamWOptimizer:
    # Khởi tạo bước học, hệ số weight_decay, beta1, beta2 và eps.
    def __init__(self, lr=0.001, weight_decay=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    # Thực hiện suy giảm trọng số trực tiếp rồi cộng bước cập nhật thích nghi của Adam.
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Tính bước cập nhật Adam (m_hat, v_hat) chỉ dựa trên grads của hàm mất mát gốc (KHÔNG cộng lambda*params vào grads).
        # 2. Áp dụng decoupled weight decay: params = params * (1.0 - self.lr * self.weight_decay).
        # 3. Trừ tiếp bước Adam: params = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps) và trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


if __name__ == "__main__":
    print(MomentumOptimizer(), AdaGradOptimizer(), RMSpropOptimizer(), AdamOptimizer(), AdamWOptimizer())
