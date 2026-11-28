import numpy as np

# Thuật toán tối ưu Adaptive Moment Estimation (Adam) kết hợp Momentum và RMSprop.
class AdamOptimizer:
    # Khởi tạo learning rate, các hệ số suy giảm moment beta1, beta2 và hằng số ổn định eps.
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    # Cập nhật tham số theo ước lượng moment bậc 1 và bậc 2 có hiệu chỉnh sai lệch.
    def update(self, params, grads):
        # Hướng dẫn:
        # 1. Khởi tạo m và v cùng kích thước params nếu là bước đầu tiên (t=0).
        # 2. Tăng bước thời gian t = t + 1.
        # 3. Cập nhật moment bậc 1: m = beta1 * m + (1 - beta1) * grads.
        # 4. Cập nhật moment bậc 2: v = beta2 * v + (1 - beta2) * (grads ** 2).
        # 5. Hiệu chỉnh bias: m_hat = m / (1 - beta1 ** t), v_hat = v / (1 - beta2 ** t).
        # 6. Cập nhật tham số: params = params - lr * m_hat / (sqrt(v_hat) + eps).
        # 7. Trả về params đã cập nhật.
        raise NotImplementedError("Hãy tự cài đặt hàm update tại đây")


if __name__ == "__main__":
    adam = AdamOptimizer(lr=0.001)
    print('AdamOptimizer initialized successfully.')
