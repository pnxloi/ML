import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.DecisionTreeEnsemble.DecisionTrees import CARTDecisionTree


# Lớp nền chung xử lý Bootstrap, Feature Subsampling và đánh giá OOB cho Random Forest.
class _BaseRandomForest(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, độ sâu, số đặc trưng con, cờ OOB và seed ngẫu nhiên.
    def __init__(self, n_estimators=20, max_depth=None, min_samples_split=2, max_features="sqrt", oob_score=False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.oob_score = oob_score
        self.random_state = random_state
        self.trees_ = []
        self.oob_score_ = None

    # Quy đổi cấu hình max_features thành số nguyên dương m_try.
    def _resolve_max_features(self, d):
        if isinstance(self.max_features, int):
            return max(1, min(self.max_features, d))
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(d)))
        if self.max_features == "third":
            return max(1, d // 3)
        return d


# Random Forest cho phân loại kết hợp Bagging và bầu chọn đa số giữa các cây CART.
class RandomForestClassifier(_BaseRandomForest):
    # Huấn luyện n_estimators cây CART phân loại trên các mẫu Bootstrap và tính độ chính xác OOB nếu bật.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        m_try = self._resolve_max_features(d)
        self.classes_ = np.unique(y)
        self.trees_ = []
        oob_votes = np.zeros((n, len(self.classes_)), dtype=int)

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = CARTDecisionTree(
                task="classification",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=m_try,
                random_state=int(rng.integers(0, 1_000_000)),
            ).fit(X[idx], y[idx])
            self.trees_.append(tree)
            if self.oob_score:
                oob_mask = np.ones(n, dtype=bool)
                oob_mask[idx] = False
                if np.any(oob_mask):
                    preds = tree.predict(X[oob_mask])
                    cls_idx = np.searchsorted(self.classes_, preds)
                    oob_votes[oob_mask, cls_idx] += 1

        if self.oob_score:
            valid = np.sum(oob_votes, axis=1) > 0
            if np.any(valid):
                oob_pred = self.classes_[np.argmax(oob_votes[valid], axis=1)]
                self.oob_score_ = float(np.mean(oob_pred == y[valid]))
        return self

    # Dự đoán nhãn lớp bằng bầu chọn đa số trên toàn bộ rừng cây.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees_])
        votes = np.column_stack([np.sum(all_preds == c, axis=0) for c in self.classes_])
        return self.classes_[np.argmax(votes, axis=1)]


# Random Forest cho hồi quy giảm phương sai bằng trung bình dự đoán của các cây CART hồi quy.
class RandomForestRegressor(_BaseRandomForest):
    # Khởi tạo rừng cây hồi quy với m_try mặc định d // 3.
    def __init__(self, n_estimators=20, max_depth=None, min_samples_split=2, max_features="third", oob_score=False, random_state=None):
        super().__init__(n_estimators, max_depth, min_samples_split, max_features, oob_score, random_state)

    # Huấn luyện rừng cây hồi quy trên các mẫu Bootstrap và tính R^2 OOB nếu bật.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        m_try = self._resolve_max_features(d)
        self.trees_ = []
        oob_sum = np.zeros(n, dtype=float)
        oob_cnt = np.zeros(n, dtype=int)

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = CARTDecisionTree(
                task="regression",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=m_try,
                random_state=int(rng.integers(0, 1_000_000)),
            ).fit(X[idx], y[idx])
            self.trees_.append(tree)
            if self.oob_score:
                oob_mask = np.ones(n, dtype=bool)
                oob_mask[idx] = False
                if np.any(oob_mask):
                    oob_sum[oob_mask] += tree.predict(X[oob_mask])
                    oob_cnt[oob_mask] += 1

        if self.oob_score:
            valid = oob_cnt > 0
            if np.any(valid):
                y_oob = oob_sum[valid] / oob_cnt[valid]
                ss_res = float(np.sum((y[valid] - y_oob) ** 2))
                ss_tot = float(np.sum((y[valid] - np.mean(y[valid])) ** 2)) + 1e-12
                self.oob_score_ = 1.0 - ss_res / ss_tot
        return self

    # Dự đoán giá trị liên tục bằng trung bình cộng các cây.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.mean([tree.predict(X) for tree in self.trees_], axis=0)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=15, max_depth=4, oob_score=True, random_state=0).fit(X, y)
    print("RF Clf acc:", float(np.mean(rf.predict(X) == y)), "OOB:", round(rf.oob_score_, 3))
    rfr = RandomForestRegressor(n_estimators=15, max_depth=4, oob_score=True, random_state=0).fit(X, X[:, 0] * 2 + X[:, 1])
    print("RF Reg OOB R2:", round(rfr.oob_score_, 3))
