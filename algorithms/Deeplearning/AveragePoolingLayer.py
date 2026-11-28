import numpy as np

# Tầng Average Pooling tính giá trị trung bình trên từng cửa sổ không gian.
class AveragePoolingLayer:
    # Khởi tạo kích thước vùng pooling và bước trượt stride.
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.orig_shape = None

    # Tính giá trị trung bình cộng trong mỗi cửa sổ kích thước pool_size x pool_size.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu hình dạng gốc của x.
        # 2. Tính trung bình trên từng vùng và trả về tensor kết quả.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Phân phối đều gradient đầu ra cho tất cả các vị trí trong cửa sổ pooling.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Chia đều grad_output cho (pool_size * pool_size).
        # 2. Mở rộng (upsample) gradient về lại kích thước ban đầu.
        # 3. Trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    avg_pool = AveragePoolingLayer()
    print('AveragePoolingLayer initialized successfully.')
