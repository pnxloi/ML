import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.DecisionTreeEnsemble.DecisionTrees import CARTDecisionTree
from algorithms.utils import sigmoid


# Gradient Boosting hồi quy (Functional Gradient Descent) khớp tuần tự các cây CART vào pseudo-residuals.
class GradientBoostingRegressor(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, tốc độ học, độ sâu tối đa, hàm mất mát ('squared_error'/'huber') và tỷ lệ mẫu con.
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3, loss="squared_error", delta=1.0, subsample=1.0, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.loss = loss
        self.delta = delta
        self.subsample = subsample
        self.random_state = random_state
        self.init_pred_ = 0.0
        self.trees_ = []

    # Tính pseudo-residual âm gradient theo hàm mất mát đã chọn.
    def _neg_gradient(self, y, F):
        r = y - F
        if self.loss == "huber":
            return np.where(np.abs(r) <= self.delta, r, self.delta * np.sign(r))
        return r

    # Huấn luyện tuần tự n_estimators cây hồi quy khớp phần dư và cộng dồn với shrinkage.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        rng = np.random.default_rng(self.random_state)
        self.init_pred_ = float(np.mean(y))
        F = np.full(X.shape[0], self.init_pred_, dtype=float)
        self.trees_ = []
        n = X.shape[0]
        sub_n = max(1, int(round(self.subsample * n)))

        for _ in range(self.n_estimators):
            r = self._neg_gradient(y, F)
            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            tree = CARTDecisionTree(task="regression", max_depth=self.max_depth).fit(X[idx], r[idx])
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    # Dự đoán đầu ra cộng dồn từ dự đoán khởi tạo và tất cả các cây.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.init_pred_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        return F


# Gradient Boosting phân loại nhị phân tối ưu hóa Binary Cross-Entropy với bước Newton một bậc tại lá.
class GradientBoostingClassifier(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, tốc độ học và độ sâu tối đa từng cây.
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.classes_ = None
        self.init_log_odds_ = 0.0
        self.trees_ = []

    # Cập nhật giá trị các nút lá của cây hồi quy theo bước Newton sum(r) / sum(p*(1-p)).
    @staticmethod
    def _update_leaf_newton(node, X, r, p):
        if node["leaf"]:
            denom = float(np.sum(p * (1.0 - p))) + 1e-12
            node["value"] = float(np.sum(r)) / denom
            return
        left = X[:, node["feature"]] <= node["threshold"]
        if np.any(left):
            GradientBoostingClassifier._update_leaf_newton(node["left"], X[left], r[left], p[left])
        if np.any(~left):
            GradientBoostingClassifier._update_leaf_newton(node["right"], X[~left], r[~left], p[~left])

    # Huấn luyện tuần tự các cây khớp pseudo-residual y - p kèm hiệu chỉnh Newton tại lá.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_bin = y_idx.astype(float)
        p0 = float(np.clip(np.mean(y_bin), 1e-6, 1.0 - 1e-6))
        self.init_log_odds_ = float(np.log(p0 / (1.0 - p0)))
        F = np.full(X.shape[0], self.init_log_odds_, dtype=float)
        self.trees_ = []

        for _ in range(self.n_estimators):
            p = sigmoid(F)
            r = y_bin - p
            tree = CARTDecisionTree(task="regression", max_depth=self.max_depth).fit(X, r)
            self._update_leaf_newton(tree.tree_, X, r, p)
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    # Dự đoán xác suất lớp dương sigmoid(F_M(x)).
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.init_log_odds_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        p1 = sigmoid(F)
        return np.column_stack([1.0 - p1, p1])

    # Dự đoán nhãn lớp với ngưỡng xác suất 0.5.
    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(60, 2))
    y_reg = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2
    gbr = GradientBoostingRegressor(n_estimators=40, learning_rate=0.1, max_depth=3).fit(X, y_reg)
    print("GBR MSE:", round(float(np.mean((gbr.predict(X) - y_reg) ** 2)), 4))
    y_cls = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.5).astype(int)
    gbc = GradientBoostingClassifier(n_estimators=30, learning_rate=0.1, max_depth=2).fit(X, y_cls)
    print("GBC acc:", float(np.mean(gbc.predict(X) == y_cls)))
