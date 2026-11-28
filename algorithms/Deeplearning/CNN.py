import numpy as np

# Mạng nơ-ron tích chập (CNN) kết hợp Conv, ReLU, Pooling và Dense Layers cho bài toán phân loại ảnh.
class ConvolutionalNeuralNetwork:
    # Khởi tạo kiến trúc mạng tích chập và tốc độ học lr.
    def __init__(self, lr=0.001):
        self.lr = lr
        self.layers = []

    # Huấn luyện mạng CNN bằng Mini-batch Gradient Descent.
    def fit(self, X, y, epochs=10, batch_size=32):
        # Hướng dẫn:
        # 1. Duyệt qua từng epoch và từng mini-batch:
        #    a. Lan truyền xuôi qua các tầng Conv -> Activation -> Pool -> Flatten -> Dense.
        #    b. Tính Cross-Entropy Loss.
        #    c. Lan truyền ngược qua các tầng để cập nhật trọng số.
        # 2. Đánh giá độ chính xác sau mỗi epoch.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán lớp có xác suất cao nhất cho tập dữ liệu ảnh đầu vào.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Lan truyền xuôi toàn bộ X qua mạng.
        # 2. Trả về argmax của xác suất đầu ra.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    cnn = ConvolutionalNeuralNetwork()
    print('ConvolutionalNeuralNetwork initialized successfully.')
