import copy
import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Mô hình Stacking (Stacked Generalization) sinh đặc trưng Out-of-Fold bằng K-Fold CV để huấn luyện Meta-learner.
class StackingEnsemble(BaseEstimator, PredictorMixin):
    # Khởi tạo danh sách mô hình cấp 0, mô hình cấp 1, số fold K và tùy chọn passthrough.
    def __init__(self, base_models, meta_model, n_folds=5, use_proba=False, passthrough=False, random_state=None):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_folds = n_folds
        self.use_proba = use_proba
        self.passthrough = passthrough
        self.random_state = random_state
        self.fitted_base_models_ = []
        self.fitted_meta_model_ = None

    # Trích xuất đặc trưng meta từ một mô hình cấp 0 dưới dạng mảng 2D.
    def _model_output(self, model, X):
        out = model.predict_proba(X) if (self.use_proba and hasattr(model, "predict_proba")) else model.predict(X)
        out = np.asarray(out, dtype=float)
        return out[:, None] if out.ndim == 1 else out

    # Sinh ma trận Out-of-Fold không rò rỉ dữ liệu rồi khớp meta_model và các base_models toàn tập.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        folds = np.array_split(rng.permutation(n), self.n_folds)

        oof_blocks = []
        self.fitted_base_models_ = []
        for proto in self.base_models:
            parts = [None] * self.n_folds
            for k in range(self.n_folds):
                val_idx = folds[k]
                tr_idx = np.concatenate([folds[j] for j in range(self.n_folds) if j != k])
                m = copy.deepcopy(proto).fit(X[tr_idx], y[tr_idx])
                parts[k] = (val_idx, self._model_output(m, X[val_idx]))
            width = parts[0][1].shape[1]
            block = np.zeros((n, width), dtype=float)
            for val_idx, pred in parts:
                block[val_idx] = pred
            oof_blocks.append(block)
            self.fitted_base_models_.append(copy.deepcopy(proto).fit(X, y))

        Z_meta = np.hstack(oof_blocks)
        if self.passthrough:
            Z_meta = np.hstack([Z_meta, X])
        self.fitted_meta_model_ = copy.deepcopy(self.meta_model).fit(Z_meta, y)
        return self

    # Sinh đặc trưng cấp 0 từ các mô hình đã khớp rồi dự đoán bằng meta_model.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        Z = np.hstack([self._model_output(m, X) for m in self.fitted_base_models_])
        if self.passthrough:
            Z = np.hstack([Z, X])
        return self.fitted_meta_model_.predict(Z)


if __name__ == "__main__":
    from algorithms.Linear.LinearRegression import LinearRegression
    from algorithms.Linear.RegularizedRegression import RidgeRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] - 1.0 * X[:, 1] + 0.1 * rng.normal(size=60)
    stack = StackingEnsemble([LinearRegression(), RidgeRegression(alpha=1.0)], LinearRegression(), n_folds=3, random_state=0).fit(X, y)
    print("Stacking MSE:", round(float(np.mean((stack.predict(X) - y) ** 2)), 4))
