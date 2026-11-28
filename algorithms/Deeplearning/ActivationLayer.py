import numpy as np

# Tầng kích hoạt phi tuyến (ReLU, Sigmoid, Tanh, Softmax) tính toán xuôi và đạo hàm lùi.
class ActivationLayer:
    # Khởi tạo loại hàm kích hoạt phi tuyến (relu, sigmoid, tanh, softmax).
    def __init__(self, activation='relu'):
        self.activation = activation
        self.input_ = None

    # Áp dụng hàm kích hoạt phi tuyến lên đầu vào x.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu x vào self.input_ phục vụ backward.
        # 2. Áp dụng công thức tương ứng (ví dụ: np.maximum(0, x) cho ReLU).
        # 3. Trả về kết quả đầu ra.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Nhân gradient đầu ra với đạo hàm của hàm kích hoạt tương ứng.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Tính đạo hàm cục bộ f'(self.input_).
        # 2. Trả về grad_output * f'(self.input_).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    act = ActivationLayer('relu')
    print('ActivationLayer initialized successfully.')
