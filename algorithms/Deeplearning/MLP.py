import numpy as np

# Mạng Perceptron đa tầng (MLP) cho bài toán phân loại và hồi quy với các hàm kích hoạt phi tuyến.
class MultilayerPerceptron:
    # Khởi tạo cấu trúc kích thước các tầng (ví dụ [n_in, 64, 32, n_out]) và tốc độ học.
    def __init__(self, layer_sizes=None, lr=0.01):
        self.layer_sizes = layer_sizes or [10, 32, 1]
        self.lr = lr
        self.weights = []
        self.biases = []

    # Khởi tạo trọng số (He/Xavier) và huấn luyện MLP bằng thuật toán Backpropagation.
    def fit(self, X, y, epochs=200):
        # Hướng dẫn:
        # 1. Khởi tạo trọng số ngẫu nhiên W_l và b_l cho từng cặp tầng kế tiếp.
        # 2. Trong mỗi epoch:
        #    a. Forward pass: tính a_l = activation(z_l) cho từng tầng, lưu lại bộ nhớ đệm.
        #    b. Tính gradient hàm mất mát tại tầng ra.
        #    c. Backward pass: tính delta_l và cập nhật W_l, b_l theo công thức gradient.
        # 3. Lưu lại lịch sử mất mát.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán đầu ra cho tập dữ liệu X.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Thực hiện forward pass trên X.
        # 2. Trả về giá trị kích hoạt tại tầng cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    mlp = MultilayerPerceptron([4, 8, 2])
    print('MultilayerPerceptron initialized successfully.')
