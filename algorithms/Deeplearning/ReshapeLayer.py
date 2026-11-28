import numpy as np

# Tầng thay đổi kích thước tensor sang hình dạng mục tiêu xác định.
class ReshapeLayer:
    # Khởi tạo hình dạng mục tiêu target_shape.
    def __init__(self, target_shape):
        self.target_shape = target_shape
        self.orig_shape = None

    # Thay đổi hình dạng của x theo self.target_shape.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu self.orig_shape = x.shape.
        # 2. Trả về x.reshape((x.shape[0],) + self.target_shape).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Định hình lại gradient về kích thước gốc ban đầu.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Trả về grad_output.reshape(self.orig_shape).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    reshape = ReshapeLayer((4, 4))
    print('ReshapeLayer initialized successfully.')
