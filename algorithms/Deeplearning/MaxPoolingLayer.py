import numpy as np

# Tầng Max Pooling lấy giá trị cực đại trên từng cửa sổ không gian để giảm kích thước tensor.
class MaxPoolingLayer:
    # Khởi tạo kích thước cửa sổ pooling và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.mask = None

    # Trượt cửa sổ và chọn giá trị lớn nhất trong mỗi vùng không gian.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu vết vị trí đạt cực đại (mask) để phục vụ lan truyền ngược.
        # 2. Trả về tensor đã giảm kích thước.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Truyền gradient chỉ về các vị trí đạt cực đại trong bước forward.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Khởi tạo dx có cùng kích thước với x ban đầu bằng 0.
        # 2. Gán gradient từ grad_output vào đúng các vị trí được lưu trong mask.
        # 3. Trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    pool = MaxPoolingLayer(pool_size=2)
    print('MaxPoolingLayer initialized successfully.')
