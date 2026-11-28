import numpy as np

# Mạng nơ-ron truyền thẳng tổng quát hỗ trợ lan truyền xuôi và lan truyền ngược Backpropagation.
class NeuralNetwork:
    # Khởi tạo danh sách các tầng mạng layers và tốc độ học lr.
    def __init__(self, layers=None, lr=0.01):
        self.layers = layers or []
        self.lr = lr

    # Lan truyền đầu vào X tuần tự qua tất cả các tầng trong mạng.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Gán out = X.
        # 2. Với từng layer trong self.layers: out = layer.forward(out).
        # 3. Trả về đầu ra cuối cùng.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược đạo hàm hàm mất mát qua từng tầng theo chiều ngược lại.
    def backward(self, grad_loss):
        # Hướng dẫn:
        # 1. Gán grad = grad_loss.
        # 2. Duyệt ngược qua self.layers (reversed): grad = layer.backward(grad, self.lr).
        # 3. Trả về gradient đầu vào.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")

    # Huấn luyện mạng qua nhiều epoch với thuật toán Mini-batch SGD.
    def fit(self, X, y, epochs=100, batch_size=32):
        # Hướng dẫn:
        # 1. Lặp qua từng epoch:
        #    a. Xáo trộn tập dữ liệu.
        #    b. Duyệt từng mini-batch: tính forward(), tính đạo hàm mất mát, tính backward() để cập nhật trọng số.
        #    c. Ghi lại giá trị mất mát sau mỗi epoch.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")


if __name__ == "__main__":
    nn = NeuralNetwork()
    print('NeuralNetwork initialized successfully.')
