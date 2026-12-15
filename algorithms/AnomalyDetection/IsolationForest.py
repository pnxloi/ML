import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Tính kỳ vọng chiều dài đường đi tìm kiếm thất bại của cây BST c(n).
def _c_factor(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - 2.0 * (n - 1.0) / n


# Cây cô lập nhị phân ngẫu nhiên (iTree) chia không gian bằng đặc trưng và ngưỡng rút đều ngẫu nhiên.
class IsolationTree:
    # Khởi tạo giới hạn chiều cao cây.
    def __init__(self, height_limit):
        self.height_limit = height_limit
        self.root_ = None

    # Xây dựng cây cô lập đệ quy từ mẫu con X.
    def _build(self, X, depth, rng):
        n, d = X.shape
        if n <= 1 or depth >= self.height_limit:
            return {"leaf": True, "size": n}
        mins, maxs = np.min(X, axis=0), np.max(X, axis=0)
        valid_cols = np.where(maxs > mins)[0]
        if valid_cols.size == 0:
            return {"leaf": True, "size": n}
        q = int(rng.choice(valid_cols))
        p = float(rng.uniform(mins[q], maxs[q]))
        left = X[:, q] < p
        return {
            "leaf": False,
            "feature": q,
            "split": p,
            "left": self._build(X[left], depth + 1, rng),
            "right": self._build(X[~left], depth + 1, rng),
        }

    # Khớp cây cô lập trên mẫu con X.
    def fit(self, X, rng):
        self.root_ = self._build(np.asarray(X, dtype=float), 0, rng)
        return self

    # Tính chiều dài đường đi cô lập h(x) cho một mẫu x.
    def path_length(self, x):
        node = self.root_
        depth = 0
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] < node["split"] else node["right"]
            depth += 1
        return depth + _c_factor(node["size"])


# Thuật toán Isolation Forest phát hiện bất thường dựa trên độ dài đường đi cô lập trung bình.
class IsolationForest(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, kích thước mẫu con max_samples, tỷ lệ bất thường contamination và seed.
    def __init__(self, n_estimators=50, max_samples=256, contamination=0.1, random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.trees_ = []
        self.psi_ = None
        self.threshold_ = None

    # Huấn luyện rừng cây cô lập và xác định ngưỡng phân vị anomaly score.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.psi_ = min(self.max_samples, X.shape[0])
        h_lim = int(np.ceil(np.log2(max(self.psi_, 2))))
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.choice(X.shape[0], size=self.psi_, replace=False)
            self.trees_.append(IsolationTree(h_lim).fit(X[idx], rng))
        self.threshold_ = float(np.quantile(self.anomaly_score(X), 1.0 - self.contamination))
        return self

    # Tính điểm bất thường chuẩn hóa s(x, psi) = 2^(-E[h(x)] / c(psi)) trong (0, 1].
    def anomaly_score(self, X):
        X = np.asarray(X, dtype=float)
        c_psi = _c_factor(self.psi_)
        mean_h = np.mean([[t.path_length(x) for x in X] for t in self.trees_], axis=0)
        return 2.0 ** (-mean_h / (c_psi + 1e-12))

    # Gán nhãn -1 cho bất thường và +1 cho mẫu bình thường.
    def predict(self, X):
        return np.where(self.anomaly_score(X) > self.threshold_, -1, 1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.5, (50, 2)), [[6.0, 6.0], [-6.0, 5.0]]])
    iso = IsolationForest(n_estimators=50, contamination=0.05, random_state=0).fit(X)
    print("IsolationForest outlier preds:", iso.predict(X[-2:]))
