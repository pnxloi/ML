import numpy as np

# Tầng lấy mẫu mở rộng kích thước không gian (Nearest-Neighbor / Bilinear Upsampling).
class UpSamplingLayer:
    # Khởi tạo hệ số phóng đại kích thước không gian scale_factor.
    def __init__(self, scale_factor=2):
        self.scale_factor = scale_factor

    # Lặp lại các phần tử không gian để mở rộng kích thước tensor.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Sử dụng np.repeat trên các trục không gian H và W theo scale_factor.
        # 2. Trả về tensor kích thước lớn hơn.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Gộp tổng gradient từ các vùng được phóng đại về lại kích thước ban đầu.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Tính tổng các khối pixel tương ứng trong grad_output.
        # 2. Trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    upsample = UpSamplingLayer(scale_factor=2)
    print('UpSamplingLayer initialized successfully.')
