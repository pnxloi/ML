import numpy as np

# Tầng ngắt kết nối ngẫu nhiên (Inverted Dropout) ngăn chặn hiện tượng quá khớp (Overfitting).
class DropoutLayer:
    # Khởi tạo xác suất loại bỏ neuron p (0 <= p < 1).
    def __init__(self, p=0.5):
        self.p = p
        self.mask = None
        self.training = True

    # Tạo mặt nạ nhị phân Bernoulli và tỷ lệ hóa theo (1 - p).
    def forward(self, x):
        # Hướng dẫn:
        # 1. Nếu self.training == False: trả về x.
        # 2. Sinh mask nhị phân: mask = (np.random.rand(*x.shape) >= self.p) / (1.0 - self.p).
        # 3. Lưu self.mask = mask.
        # 4. Trả về x * mask.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Truyền gradient chỉ qua các neuron không bị ngắt trong bước forward.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Nếu self.training == False: trả về grad_output.
        # 2. Trả về grad_output * self.mask.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    drop = DropoutLayer(p=0.2)
    print('DropoutLayer initialized successfully.')
