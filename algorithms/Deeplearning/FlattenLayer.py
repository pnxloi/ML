import numpy as np

# Tầng trải phẳng tensor nhiều chiều thành ma trận 2D (Batch_size, Features).
class FlattenLayer:
    # Khởi tạo tầng trải phẳng dữ liệu.
    def __init__(self):
        self.orig_shape = None

    # Chuyển đổi tensor x thành dạng 2D: (x.shape[0], -1).
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu lại hình dạng gốc của x vào self.orig_shape.
        # 2. Trả về x.reshape(x.shape[0], -1).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Định hình lại gradient đầu ra về đúng kích thước gốc ban đầu.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Trả về grad_output.reshape(self.orig_shape).
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    flatten = FlattenLayer()
    print('FlattenLayer initialized successfully.')
