from itertools import combinations, combinations_with_replacement
import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Rời rạc hóa đặc trưng liên tục thành các thùng đều độ rộng hoặc đều tần suất.
class FeatureBinner(BaseEstimator, TransformerMixin):
    # Khởi tạo số thùng và chiến lược chia ('uniform' hoặc 'quantile').
    def __init__(self, n_bins=5, strategy="quantile"):
        self.n_bins = n_bins
        self.strategy = strategy
        self.bin_edges_ = []

    # Xác định các mốc biên phân chia cho từng cột.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.bin_edges_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.strategy == "uniform":
                edges = np.linspace(np.min(col), np.max(col), self.n_bins + 1)
            elif self.strategy == "quantile":
                edges = np.quantile(col, np.linspace(0.0, 1.0, self.n_bins + 1))
            else:
                raise ValueError(f"Chiến lược không hợp lệ: {self.strategy}")
            self.bin_edges_.append(np.unique(edges))
        return self

    # Ánh xạ giá trị liên tục thành chỉ số thùng nguyên.
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = [
            np.digitize(X[:, j], self.bin_edges_[j][1:-1], right=False)
            for j in range(X.shape[1])
        ]
        return np.column_stack(cols)


# Mở rộng không gian đặc trưng thành các đơn thức đa thức bậc <= degree và tương tác.
class PolynomialFeatures(BaseEstimator, TransformerMixin):
    # Khởi tạo bậc tối đa, cờ chỉ giữ số hạng tương tác và cờ thêm cột bias.
    def __init__(self, degree=2, interaction_only=False, include_bias=True):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.combinations_ = []

    # Sinh danh sách tổ hợp chỉ số đặc trưng cho mọi bậc từ 1 đến degree.
    def fit(self, X, y=None):
        d = np.asarray(X).shape[1]
        comb_fn = combinations if self.interaction_only else combinations_with_replacement
        self.combinations_ = []
        for deg in range(1, self.degree + 1):
            self.combinations_.extend(comb_fn(range(d), deg))
        return self

    # Tính ma trận đặc trưng đa thức mở rộng Phi(X).
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = [np.ones(X.shape[0])] if self.include_bias else []
        for comb in self.combinations_:
            cols.append(np.prod(X[:, comb], axis=1))
        return np.column_stack(cols)


if __name__ == "__main__":
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    print("Binner:", FeatureBinner(n_bins=2).fit_transform(X).tolist())
    print("Poly:", PolynomialFeatures(degree=2).fit_transform(X).shape)
