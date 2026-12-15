import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Tính Entropy Shannon H(y) cho vector nhãn rời rạc.
def _entropy(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / y.size
    return float(-np.sum(p * np.log2(p + 1e-12)))


# Tính độ bất thuần Gini cho vector nhãn rời rạc.
def _gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / y.size
    return float(1.0 - np.sum(p ** 2))


# Trả về nhãn phổ biến nhất của vector y.
def _majority_class(y):
    vals, counts = np.unique(y, return_counts=True)
    return vals[np.argmax(counts)]


# Cây quyết định ID3 cho đặc trưng rời rạc tối đa hóa Information Gain.
class ID3DecisionTree(BaseEstimator, PredictorMixin):
    # Khởi tạo độ sâu tối đa và số mẫu tối thiểu để tách nút.
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    # Xây dựng cây ID3 đệ quy theo thuộc tính có Information Gain lớn nhất.
    def _build(self, X, y, features, depth):
        default_label = _majority_class(y)
        if np.unique(y).size == 1 or not features or y.size < self.min_samples_split:
            return {"leaf": True, "value": default_label}
        if self.max_depth is not None and depth >= self.max_depth:
            return {"leaf": True, "value": default_label}

        parent_h = _entropy(y)
        best_f, best_ig = None, -1.0
        for f in features:
            vals = np.unique(X[:, f])
            cond_h = sum((np.sum(X[:, f] == v) / y.size) * _entropy(y[X[:, f] == v]) for v in vals)
            ig = parent_h - cond_h
            if ig > best_ig:
                best_ig, best_f = ig, f
        if best_ig <= 1e-12:
            return {"leaf": True, "value": default_label}

        rem = [f for f in features if f != best_f]
        children = {v: self._build(X[X[:, best_f] == v], y[X[:, best_f] == v], rem, depth + 1) for v in np.unique(X[:, best_f])}
        return {"leaf": False, "feature": best_f, "default": default_label, "children": children}

    # Khớp cây ID3 trên dữ liệu rời rạc (X, y).
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.tree_ = self._build(X, y, list(range(X.shape[1])), 0)
        return self

    # Dự đoán nhãn cho một mẫu x bằng duyệt cây ID3.
    def _predict_one(self, x, node):
        while not node["leaf"]:
            val = x[node["feature"]]
            if val not in node["children"]:
                return node["default"]
            node = node["children"][val]
        return node["value"]

    # Dự đoán nhãn cho toàn bộ tập dữ liệu X.
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.tree_) for x in X])


# Cây quyết định C4.5 sử dụng Gain Ratio và hỗ trợ tìm ngưỡng nhị phân cho đặc trưng liên tục.
class C45DecisionTree(BaseEstimator, PredictorMixin):
    # Khởi tạo độ sâu tối đa và số mẫu tối thiểu mỗi nhánh.
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    # Tìm đặc trưng và ngưỡng nhị phân đạt Gain Ratio lớn nhất.
    def _best_split(self, X, y):
        parent_h = _entropy(y)
        n = y.size
        best = (None, None, -1.0)
        for j in range(X.shape[1]):
            vals = np.unique(X[:, j])
            if vals.size <= 1:
                continue
            thresholds = 0.5 * (vals[:-1] + vals[1:])
            for thr in thresholds:
                left = X[:, j] <= thr
                n_l = int(np.sum(left))
                n_r = n - n_l
                if n_l == 0 or n_r == 0:
                    continue
                p_l, p_r = n_l / n, n_r / n
                ig = parent_h - (p_l * _entropy(y[left]) + p_r * _entropy(y[~left]))
                split_info = -(p_l * np.log2(p_l + 1e-12) + p_r * np.log2(p_r + 1e-12))
                gr = ig / (split_info + 1e-12)
                if gr > best[2]:
                    best = (j, float(thr), gr)
        return best

    # Xây dựng cây nhị phân C4.5 đệ quy.
    def _build(self, X, y, depth):
        label = _majority_class(y)
        if np.unique(y).size == 1 or y.size < self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
            return {"leaf": True, "value": label}
        j, thr, gr = self._best_split(X, y)
        if j is None or gr <= 1e-12:
            return {"leaf": True, "value": label}
        left = X[:, j] <= thr
        return {
            "leaf": False,
            "feature": j,
            "threshold": thr,
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    # Khớp cây C4.5 trên dữ liệu liên tục (X, y).
    def fit(self, X, y):
        self.tree_ = self._build(np.asarray(X, dtype=float), np.asarray(y), 0)
        return self

    # Dự đoán nhãn cho tập dữ liệu X.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        preds = []
        for x in X:
            node = self.tree_
            while not node["leaf"]:
                node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            preds.append(node["value"])
        return np.array(preds)


# Cây quyết định nhị phân CART cho Phân loại (Gini/Entropy) và Hồi quy (MSE) kèm tỉa cành Cost-Complexity.
class CARTDecisionTree(BaseEstimator, PredictorMixin):
    # Khởi tạo loại bài toán, tiêu chí impurity, giới hạn cây, số đặc trưng con và hệ số tỉa ccp_alpha.
    def __init__(self, task="classification", criterion="gini", max_depth=None, min_samples_split=2, max_features=None, ccp_alpha=0.0, random_state=None):
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state
        self.tree_ = None

    # Tính độ bất thuần của vector mục tiêu y.
    def _impurity(self, y):
        if self.task == "regression":
            return float(np.var(y))
        return _entropy(y) if self.criterion == "entropy" else _gini(y)

    # Trả về giá trị dự đoán nút lá (nhãn đa số hoặc trung bình).
    def _leaf_value(self, y):
        return float(np.mean(y)) if self.task == "regression" else _majority_class(y)

    # Tìm phép chia nhị phân tối ưu (feature, threshold) tối đa hóa độ giảm bất thuần.
    def _best_split(self, X, y, rng):
        n, d = X.shape
        parent_imp = self._impurity(y)
        feats = np.arange(d)
        if self.max_features is not None and self.max_features < d:
            feats = rng.choice(d, size=self.max_features, replace=False)

        best_j, best_thr, best_gain = None, None, 0.0
        for j in feats:
            vals = np.unique(X[:, j])
            if vals.size <= 1:
                continue
            thresholds = 0.5 * (vals[:-1] + vals[1:])
            for thr in thresholds:
                left = X[:, j] <= thr
                n_l = int(np.sum(left))
                n_r = n - n_l
                if n_l == 0 or n_r == 0:
                    continue
                gain = parent_imp - (n_l / n) * self._impurity(y[left]) - (n_r / n) * self._impurity(y[~left])
                if gain > best_gain:
                    best_j, best_thr, best_gain = int(j), float(thr), gain
        return best_j, best_thr, best_gain

    # Xây dựng cây nhị phân CART đệ quy lưu thêm sai số tái thay thế phục vụ tỉa cành.
    def _build(self, X, y, depth, rng):
        val = self._leaf_value(y)
        node_err = float(np.sum((y - val) ** 2)) if self.task == "regression" else float(np.sum(y != val))
        stop = (
            y.size < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or (self.task == "classification" and np.unique(y).size == 1)
            or (self.task == "regression" and np.var(y) < 1e-12)
        )
        if stop:
            return {"leaf": True, "value": val, "error": node_err}
        j, thr, gain = self._best_split(X, y, rng)
        if j is None or gain <= 1e-12:
            return {"leaf": True, "value": val, "error": node_err}
        left = X[:, j] <= thr
        return {
            "leaf": False,
            "feature": j,
            "threshold": thr,
            "value": val,
            "error": node_err,
            "left": self._build(X[left], y[left], depth + 1, rng),
            "right": self._build(X[~left], y[~left], depth + 1, rng),
        }

    # Thực hiện tỉa cành hậu xử lý Cost-Complexity Pruning với ngưỡng ccp_alpha.
    def _prune(self, node, n_total):
        if node["leaf"]:
            return node["error"] / n_total, 1
        err_l, leaves_l = self._prune(node["left"], n_total)
        err_r, leaves_r = self._prune(node["right"], n_total)
        sub_err = err_l + err_r
        sub_leaves = leaves_l + leaves_r
        node_err = node["error"] / n_total
        alpha_eff = (node_err - sub_err) / max(sub_leaves - 1, 1)
        if alpha_eff <= self.ccp_alpha:
            node["leaf"] = True
            node.pop("left", None)
            node.pop("right", None)
            return node_err, 1
        return sub_err, sub_leaves

    # Khớp cây CART và chạy tỉa cành nếu ccp_alpha > 0.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.tree_ = self._build(X, y, 0, rng)
        if self.ccp_alpha > 0.0:
            self._prune(self.tree_, X.shape[0])
        return self

    # Dự đoán nhãn lớp hoặc giá trị liên tục cho X.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        preds = []
        for x in X:
            node = self.tree_
            while not node["leaf"]:
                node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            preds.append(node["value"])
        return np.array(preds)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_cat = rng.integers(0, 3, size=(40, 3))
    y_cat = (X_cat[:, 0] == 1).astype(int)
    print("ID3 acc:", float(np.mean(ID3DecisionTree().fit(X_cat, y_cat).predict(X_cat) == y_cat)))
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    print("C4.5 acc:", float(np.mean(C45DecisionTree(max_depth=4).fit(X, y).predict(X) == y)))
    print("CART acc:", float(np.mean(CARTDecisionTree(max_depth=4, ccp_alpha=0.01).fit(X, y).predict(X) == y)))
