import numpy as np

# Tầng đệm thêm các giá trị 0 quanh các biên không gian của tensor.
class ZeroPaddingLayer:
    # Khởi tạo số lượng hàng và cột số 0 cần bổ sung quanh biên (padding).
    def __init__(self, padding=1):
        self.padding = padding

    # Bổ sung các hàng và cột giá trị 0 quanh tensor x bằng np.pad.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Áp dụng np.pad lên các trục không gian H và W với độ rộng padding.
        # 2. Trả về tensor đã đệm.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Cắt bỏ phần gradient đệm 0 và giữ lại phần gradient của tensor gốc.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Cắt slice bỏ vùng padding quanh biên.
        # 2. Trả về gradient đầu vào tương ứng.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    pad = ZeroPaddingLayer(padding=2)
    print('ZeroPaddingLayer initialized successfully.')
