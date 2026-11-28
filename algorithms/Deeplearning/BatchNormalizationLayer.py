import numpy as np

# Tầng chuẩn hóa theo lô (Batch Normalization) ổn định phân phối kích hoạt nội tại.
class BatchNormalizationLayer:
    # Khởi tạo tham số co dãn gamma, dịch chuyển beta và các thống kê chạy (running mean/var).
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))
        self.training = True

    # Chuẩn hóa mini-batch về kỳ vọng 0 và phương sai 1, sau đó co dãn theo gamma và beta.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Nếu training: tính mean và var của batch, cập nhật running_mean và running_var.
        # 2. Tính x_hat = (x - mean) / sqrt(var + eps).
        # 3. Lưu biến đệm phục vụ backward.
        # 4. Trả về self.gamma * x_hat + self.beta.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Tính đạo hàm theo gamma, beta và lan truyền ngược gradient theo x.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Tính dgamma = sum(grad_output * x_hat).
        # 2. Tính dbeta = sum(grad_output).
        # 3. Tính dx theo công thức chuỗi đạo hàm Batch Normalization.
        # 4. Cập nhật gamma và beta, trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    bn = BatchNormalizationLayer(num_features=10)
    print('BatchNormalizationLayer initialized successfully.')
