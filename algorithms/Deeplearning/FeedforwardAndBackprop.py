import numpy as np


# Lớp kết nối đầy đủ (Dense / Linear Layer) hỗ trợ khởi tạo Xavier/He và lan truyền ngược Reverse-mode AD.
class DenseLayer:
    # Khởi tạo trọng số W (in_features, out_features) theo chuẩn Xavier/He và bias b bằng 0.
    def __init__(self, in_features, out_features, init="he", random_state=None):
        self.in_features = in_features
        self.out_features = out_features
        self.init = init
        self.random_state = random_state
        self.W = None
        self.b = None
        self.dW = None
        self.db = None
        self.X_cache_ = None

    # Lan truyền xuôi Z = X @ W + b và lưu X vào bộ nhớ đệm cho bước backward.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Nếu self.W is None: khởi tạo theo Xavier sqrt(2/(in+out)) hoặc He sqrt(2/in) và b = zeros((1, out)).
        # 2. Lưu self.X_cache_ = X và trả về X @ self.W + self.b.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Lan truyền ngược tính dW = X^T dZ, db = sum(dZ) và trả về gradient theo đầu vào dX = dZ @ W^T.
    def backward(self, dZ):
        # Hướng dẫn:
        # 1. Tính self.dW = self.X_cache_.T @ dZ và self.db = np.sum(dZ, axis=0, keepdims=True).
        # 2. Trả về dZ @ self.W.T.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Lớp hàm kích hoạt phi tuyến (ReLU, LeakyReLU, Sigmoid, Tanh, GELU) kèm đạo hàm nội bộ.
class ActivationLayer:
    # Khởi tạo tên hàm kích hoạt và tham số phụ (ví dụ alpha cho LeakyReLU).
    def __init__(self, activation="relu", alpha=0.01):
        self.activation = activation
        self.alpha = alpha
        self.Z_cache_ = None
        self.A_cache_ = None

    # Áp dụng hàm kích hoạt phi tuyến lên tensor tiền kích hoạt Z.
    def forward(self, Z):
        # Hướng dẫn:
        # 1. Lưu Z vào self.Z_cache_ và tính A theo self.activation ('relu', 'leaky_relu', 'sigmoid', 'tanh').
        # 2. Lưu A vào self.A_cache_ và trả về A.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Nhân phần tử gradient thượng nguồn dA với đạo hàm cục bộ f'(Z).
    def backward(self, dA):
        # Hướng dẫn:
        # 1. Tính local_grad theo self.activation (ví dụ ReLU: (Z > 0), Sigmoid: A*(1 - A), Tanh: 1 - A^2).
        # 2. Trả về dA * local_grad.
        raise NotImplementedError("Hãy tự cài đặt hàm backward tại đây")


# Mạng truyền thẳng nhiều tầng (Multilayer Perceptron) kết nối tuần tự Dense + Activation và tối ưu Backprop.
class MultilayerPerceptron:
    # Khởi tạo danh sách kiến trúc tầng, hàm mất mát ('mse' hoặc 'cross_entropy') và tốc độ học.
    def __init__(self, layers=None, loss="cross_entropy", lr=0.01):
        self.layers = layers if layers is not None else []
        self.loss = loss
        self.lr = lr

    # Thực hiện lượt truyền xuôi qua toàn bộ danh sách self.layers.
    def forward(self, X):
        # Hướng dẫn:
        # 1. Duyệt từng layer trong self.layers: out = layer.forward(out) và trả về đầu ra tầng cuối.
        raise NotImplementedError("Hãy tự cài đặt hàm forward tại đây")

    # Thực hiện lan truyền ngược từ đạo hàm hàm mất mát cuối về tầng đầu và cập nhật tham số.
    def train_step(self, X, y):
        # Hướng dẫn:
        # 1. Chạy forward(X), tính giá trị loss và gradient khởi đầu dOut (dùng Softmax+CrossEntropy gộp p - y ổn định).
        # 2. Duyệt ngược reversed(self.layers): grad = layer.backward(grad).
        # 3. Cập nhật W, b của các DenseLayer bằng SGD (hoặc bộ tối ưu từ Optimization/GradientDescentVariants.py).
        raise NotImplementedError("Hãy tự cài đặt hàm train_step tại đây")


if __name__ == "__main__":
    print(DenseLayer(4, 8), ActivationLayer("relu"), MultilayerPerceptron())
