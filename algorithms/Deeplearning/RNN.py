import numpy as np

# Mạng nơ-ron hồi quy hoàn chỉnh (RNN) cho dữ liệu chuỗi tuần tự.
class RecurrentNeuralNetwork:
    # Khởi tạo kích thước đầu vào, số đơn vị ẩn, kích thước đầu ra và learning rate.
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lr = lr

    # Huấn luyện RNN bằng thuật toán BPTT (Backpropagation Through Time).
    def fit(self, X_seqs, y_seqs, epochs=50):
        # Hướng dẫn:
        # 1. Trong từng epoch, duyệt qua từng chuỗi dữ liệu:
        #    a. Forward pass tính toàn bộ trạng thái ẩn và đầu ra dự đoán.
        #    b. Tính mất mát trên chuỗi.
        #    c. Backward pass truyền ngược gradient qua các bước thời gian.
        #    d. Cắt tỉa gradient (Gradient Clipping) để chống bùng nổ gradient.
        #    e. Cập nhật trọng số mạng.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán chuỗi đầu ra từ chuỗi đầu vào.
    def predict(self, X_seq):
        # Hướng dẫn:
        # 1. Thực hiện forward pass trên chuỗi X_seq.
        # 2. Trả về chuỗi đầu ra.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    rnn = RecurrentNeuralNetwork(4, 8, 2)
    print('RecurrentNeuralNetwork initialized successfully.')
