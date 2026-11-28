import numpy as np

# Tầng đệm thêm các giá trị hằng số tùy chọn quanh biên của tensor.
class ConstantPaddingLayer:
    # Khởi tạo độ dày đệm padding và giá trị hằng số constant_value.
    def __init__(self, padding=1, constant_value=0.0):
        self.padding = padding
        self.constant_value = constant_value

    # Bổ sung vùng đệm hằng số quanh các trục không gian của tensor.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Dùng np.pad với mode='constant' và constant_values=constant_value.
        # 2. Trả về tensor kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Trích xuất vùng gradient tương ứng với phần dữ liệu gốc bên trong.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Cắt bỏ vùng biên padding khỏi grad_output.
        # 2. Trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    cpad = ConstantPaddingLayer(constant_value=1.0)
    print('ConstantPaddingLayer initialized successfully.')
