import numpy as np

# Tầng kết nối đầy đủ (Fully-Connected / Linear Layer): y = x @ W + b.
class DenseLayer:
    # Khởi tạo ma trận trọng số W (He/Xavier) và vector bias b.
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * 0.01
        self.b = np.zeros((1, out_features))
        self.x = None

    # Tính phép nhân ma trận kết hợp bias: out = x @ W + b.
    def forward(self, x):
        # Hướng dẫn:
        # 1. Lưu x vào self.x.
        # 2. Trả về np.dot(x, self.W) + self.b.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Tính đạo hàm theo trọng số, bias và truyền ngược đạo hàm theo x.
    def backward(self, grad_output, lr=0.01):
        # Hướng dẫn:
        # 1. Tính dW = self.x.T @ grad_output.
        # 2. Tính db = np.sum(grad_output, axis=0, keepdims=True).
        # 3. Tính dx = grad_output @ self.W.T.
        # 4. Cập nhật: self.W -= lr * dW, self.b -= lr * db.
        # 5. Trả về dx.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


if __name__ == "__main__":
    dense = DenseLayer(4, 2)
    print('DenseLayer initialized successfully.')
