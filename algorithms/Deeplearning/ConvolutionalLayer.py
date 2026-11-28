import numpy as np

# Tầng tích chập 2D (Conv2D) trích xuất đặc trưng không gian bằng bộ lọc kernel.
class ConvolutionalLayer:
    # Khởi tạo kích thước bộ lọc, bước nhảy stride và phần đệm padding.
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
        self.b = np.zeros(out_channels)

    # Thực hiện phép tích chập 2D trên tensor đầu vào (N, C, H, W).
    def forward(self, x):
        # Hướng dẫn:
        # 1. Đệm dữ liệu x nếu padding > 0.
        # 2. Trượt từng kernel qua các cửa sổ không gian theo bước nhảy stride.
        # 3. Tính tích vô hướng từng phần tử và cộng bias.
        # 4. Trả về feature maps kích thước (N, out_channels, H_out, W_out).
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Tính đạo hàm theo trọng số kernel dW, bias db và đầu vào dx.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Tính tích chập giữa đầu vào đã đệm và grad_output để tìm dW.
        # 2. Tính tổng grad_output để tìm db.
        # 3. Tính tích chập chuyển vị (Full convolution) với kernel xoay 180 độ để tìm dx.
        # 4. Cập nhật W và b, trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    conv = ConvolutionalLayer(1, 4, kernel_size=3)
    print('ConvolutionalLayer initialized successfully.')
