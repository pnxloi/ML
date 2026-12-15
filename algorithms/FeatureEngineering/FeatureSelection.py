import copy
import numpy as np
from algorithms.base import BaseEstimator, TransformerMixin


# Chọn lọc đặc trưng Filter bằng Variance Threshold, ANOVA F-test hoặc Mutual Information rời rạc.
class FilterFeatureSelector(BaseEstimator, TransformerMixin):
    # Khởi tạo phương pháp lọc, số đặc trưng giữ lại k và ngưỡng phương sai.
    def __init__(self, method="anova_f", k=5, threshold=0.0, n_bins=10):
        self.method = method
        self.k = k
        self.threshold = threshold
        self.n_bins = n_bins
        self.scores_ = None
        self.selected_indices_ = None

    # Tính điểm thống kê F của ANOVA một chiều cho từng đặc trưng theo nhãn lớp y.
    def _anova_f(self, X, y):
        classes = np.unique(y)
        n = X.shape[0]
        overall_mean = np.mean(X, axis=0)
        ss_between = np.zeros(X.shape[1])
        ss_within = np.zeros(X.shape[1])
        for c in classes:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            ss_between += X_c.shape[0] * (mean_c - overall_mean) ** 2
            ss_within += np.sum((X_c - mean_c) ** 2, axis=0)
        msb = ss_between / max(len(classes) - 1, 1)
        msw = ss_within / max(n - len(classes), 1)
        return msb / (msw + 1e-12)

    # Ước lượng Mutual Information rời rạc giữa từng cột đặc trưng và nhãn y.
    def _mutual_info(self, X, y):
        n = X.shape[0]
        y_vals = np.unique(y)
        scores = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            edges = np.unique(np.quantile(X[:, j], np.linspace(0.0, 1.0, self.n_bins + 1)))
            x_bin = np.digitize(X[:, j], edges[1:-1])
            x_vals = np.unique(x_bin)
            mi = 0.0
            for xv in x_vals:
                px = np.mean(x_bin == xv)
                for yv in y_vals:
                    py = np.mean(y == yv)
                    pxy = np.mean((x_bin == xv) & (y == yv))
                    if pxy > 0:
                        mi += pxy * np.log(pxy / (px * py + 1e-15))
            scores[j] = mi
        return scores

    # Tính điểm đánh giá và chọn ra các chỉ số đặc trưng tốt nhất.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "variance":
            self.scores_ = np.var(X, axis=0)
            self.selected_indices_ = np.where(self.scores_ > self.threshold)[0]
            return self
        if self.method == "anova_f":
            self.scores_ = self._anova_f(X, np.asarray(y))
        elif self.method == "mutual_info":
            self.scores_ = self._mutual_info(X, np.asarray(y))
        else:
            raise ValueError(f"Phương pháp không hợp lệ: {self.method}")
        k = min(self.k, X.shape[1])
        self.selected_indices_ = np.sort(np.argsort(self.scores_)[::-1][:k])
        return self

    # Cắt ma trận X giữ lại đúng các đặc trưng đã chọn.
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_indices_]


# Chọn lọc đặc trưng Wrapper theo chiến lược loại trừ đệ quy (RFE).
class RecursiveFeatureElimination(BaseEstimator, TransformerMixin):
    # Khởi tạo mô hình cơ sở, số đặc trưng đích và số đặc trưng loại bỏ mỗi vòng.
    def __init__(self, estimator, n_features_to_select=5, step=1):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.support_ = None
        self.ranking_ = None

    # Trích xuất độ lớn tầm quan trọng đặc trưng từ mô hình đã khớp.
    @staticmethod
    def _feature_importance(model):
        for attr in ("weights_", "weights", "coef_", "feature_importances_"):
            if hasattr(model, attr) and getattr(model, attr) is not None:
                imp = np.asarray(getattr(model, attr), dtype=float)
                return np.mean(np.abs(imp), axis=0) if imp.ndim > 1 else np.abs(imp)
        raise AttributeError("Estimator cần cung cấp weights_/coef_/feature_importances_.")

    # Lặp huấn luyện mô hình và loại dần các đặc trưng có trọng số nhỏ nhất.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        d = X.shape[1]
        active = list(range(d))
        ranking = np.ones(d, dtype=int)
        rank_level = 2
        while len(active) > self.n_features_to_select:
            model = copy.deepcopy(self.estimator)
            model.fit(X[:, active], y)
            imp = self._feature_importance(model)
            n_remove = min(self.step, len(active) - self.n_features_to_select)
            drop_local = np.argsort(imp)[:n_remove]
            for idx in sorted(drop_local, reverse=True):
                ranking[active.pop(idx)] = rank_level
            rank_level += 1
        self.support_ = np.zeros(d, dtype=bool)
        self.support_[active] = True
        self.ranking_ = ranking
        return self

    # Trả về tập cột đặc trưng được giữ lại.
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]


# Chọn lọc đặc trưng tuần tự tiến (SFS) hoặc lùi (SBS) dựa trên điểm validation.
class SequentialFeatureSelector(BaseEstimator, TransformerMixin):
    # Khởi tạo mô hình cơ sở, hàm chấm điểm scorer, số đặc trưng đích và hướng chọn.
    def __init__(self, estimator, scorer, n_features_to_select=5, direction="forward"):
        self.estimator = estimator
        self.scorer = scorer
        self.n_features_to_select = n_features_to_select
        self.direction = direction
        self.selected_indices_ = None

    # Đánh giá tập con cột cols trên tập validation.
    def _eval_subset(self, cols, X_train, y_train, X_val, y_val):
        model = copy.deepcopy(self.estimator)
        model.fit(X_train[:, cols], y_train)
        return self.scorer(y_val, model.predict(X_val[:, cols]))

    # Tìm tập con đặc trưng tham lam theo hướng tiến hoặc lùi.
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train = np.asarray(X_train, dtype=float)
        X_val = X_train if X_val is None else np.asarray(X_val, dtype=float)
        y_val = y_train if y_val is None else y_val
        d = X_train.shape[1]
        k = min(self.n_features_to_select, d)
        if self.direction == "forward":
            selected = []
            remaining = list(range(d))
            while len(selected) < k:
                best_f = max(remaining, key=lambda f: self._eval_subset(selected + [f], X_train, y_train, X_val, y_val))
                selected.append(best_f)
                remaining.remove(best_f)
        else:
            selected = list(range(d))
            while len(selected) > k:
                drop_f = max(selected, key=lambda f: self._eval_subset([c for c in selected if c != f], X_train, y_train, X_val, y_val))
                selected.remove(drop_f)
        self.selected_indices_ = np.sort(selected)
        return self

    # Chiếu X lên các đặc trưng đã chọn.
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_indices_]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    print("ANOVA top-2:", FilterFeatureSelector("anova_f", k=2).fit(X, y).selected_indices_)
    print("MI top-2:", FilterFeatureSelector("mutual_info", k=2).fit(X, y).selected_indices_)
