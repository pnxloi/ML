from abc import ABC, abstractmethod
import numpy as np


# Giao diện cơ sở cho mọi mô hình học máy có khả năng huấn luyện từ dữ liệu.
class BaseEstimator(ABC):
    # Huấn luyện mô hình trên dữ liệu X (và nhãn y nếu có giám sát).
    @abstractmethod
    def fit(self, X, y=None):
        pass


# Mixin cung cấp hàm fit_transform cho các bộ biến đổi dữ liệu.
class TransformerMixin:
    # Khớp tham số trên X rồi trả về dữ liệu đã biến đổi.
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# Mixin cung cấp giao diện dự đoán cho các mô hình có giám sát và phát hiện bất thường.
class PredictorMixin(ABC):
    # Dự đoán đầu ra cho dữ liệu mới X.
    @abstractmethod
    def predict(self, X):
        pass


# Mixin cung cấp hàm fit_predict cho các thuật toán phân cụm.
class ClusterMixin:
    # Phân cụm dữ liệu X và trả về nhãn cụm tương ứng.
    def fit_predict(self, X):
        self.fit(X)
        return self.labels_


# Giao diện chung cho các bộ tối ưu hóa dựa trên gradient.
class BaseOptimizer(ABC):
    # Cập nhật và trả về tham số mới từ tham số hiện tại và gradient.
    @abstractmethod
    def step(self, params, grads):
        pass


# Giao diện chung cho các hàm nhân xác định dương (Mercer Kernel).
class BaseKernel(ABC):
    # Tính ma trận Gram K(X, Y).
    @abstractmethod
    def __call__(self, X, Y=None):
        pass


# Hàm nhân tuyến tính K(x, y) = x^T y.
class LinearKernel(BaseKernel):
    # Tính tích vô hướng giữa mọi cặp mẫu trong X và Y.
    def __call__(self, X, Y=None):
        Y = X if Y is None else Y
        return X @ Y.T


# Hàm nhân đa thức K(x, y) = (gamma * x^T y + coef0)^degree.
class PolynomialKernel(BaseKernel):
    # Khởi tạo bậc đa thức, hệ số co giãn gamma và hằng số coef0.
    def __init__(self, degree=3, gamma=1.0, coef0=1.0):
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0

    # Tính ma trận Gram đa thức giữa X và Y.
    def __call__(self, X, Y=None):
        Y = X if Y is None else Y
        return (self.gamma * (X @ Y.T) + self.coef0) ** self.degree


# Hàm nhân Gaussian RBF K(x, y) = exp(-gamma * ||x - y||^2).
class RBFKernel(BaseKernel):
    # Khởi tạo tham số độ rộng gamma > 0.
    def __init__(self, gamma=1.0):
        self.gamma = gamma

    # Tính ma trận Gram RBF ổn định số học giữa X và Y.
    def __call__(self, X, Y=None):
        Y = X if Y is None else Y
        sq_dists = (
            np.sum(X ** 2, axis=1, keepdims=True)
            + np.sum(Y ** 2, axis=1)
            - 2.0 * (X @ Y.T)
        )
        return np.exp(-self.gamma * np.maximum(sq_dists, 0.0))


# Giao diện chung cho mọi tầng mạng nơ-ron hỗ trợ truyền xuôi và lan truyền ngược.
class BaseLayer(ABC):
    # Thực hiện truyền xuôi qua tầng.
    @abstractmethod
    def forward(self, X, training=True):
        pass

    # Thực hiện lan truyền ngược gradient qua tầng.
    @abstractmethod
    def backward(self, d_out):
        pass

    # Trả về danh sách các cặp (tham số, gradient) cần cập nhật của tầng.
    def params_and_grads(self):
        return []
