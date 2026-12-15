import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Bộ phân loại AdaBoost (FSAM với Exponential Loss) kết hợp tuần tự các Decision Stump có trọng số.
class AdaBoostClassifier(BaseEstimator, PredictorMixin):
    # Khởi tạo số bộ học yếu và tốc độ học shrinkage.
    def __init__(self, n_estimators=30, learning_rate=1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.classes_ = None
        self.stumps_ = []
        self.alphas_ = []

    # Tìm Decision Stump tối thiểu hóa tổng trọng số lỗi phân loại trên phân phối mẫu w.
    @staticmethod
    def _fit_stump(X, y_signed, w):
        best = {"feature": 0, "threshold": 0.0, "polarity": 1.0, "error": np.inf}
        for j in range(X.shape[1]):
            vals = np.unique(X[:, j])
            thresholds = vals if vals.size == 1 else 0.5 * (vals[:-1] + vals[1:])
            for thr in thresholds:
                for pol in (1.0, -1.0):
                    pred = np.where(pol * (X[:, j] - thr) >= 0.0, 1.0, -1.0)
                    err = float(np.sum(w[pred != y_signed]))
                    if err < best["error"]:
                        best = {"feature": j, "threshold": float(thr), "polarity": pol, "error": err}
        return best

    # Huấn luyện chuỗi bộ học yếu và cập nhật trọng số mẫu theo hàm mũ.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        y_s = np.where(y_idx == 1, 1.0, -1.0)
        n = X.shape[0]
        w = np.full(n, 1.0 / n, dtype=float)
        self.stumps_ = []
        self.alphas_ = []

        for _ in range(self.n_estimators):
            stump = self._fit_stump(X, y_s, w)
            err = float(np.clip(stump["error"], 1e-10, 1.0 - 1e-10))
            if err >= 0.5:
                break
            alpha = 0.5 * self.learning_rate * float(np.log((1.0 - err) / err))
            pred = np.where(stump["polarity"] * (X[:, stump["feature"]] - stump["threshold"]) >= 0.0, 1.0, -1.0)
            w *= np.exp(-alpha * y_s * pred)
            w /= np.sum(w)
            self.stumps_.append(stump)
            self.alphas_.append(alpha)
        return self

    # Kết hợp tuyến tính có trọng số các Decision Stump để dự đoán nhãn lớp.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        scores = np.zeros(X.shape[0], dtype=float)
        for stump, alpha in zip(self.stumps_, self.alphas_):
            pred = np.where(stump["polarity"] * (X[:, stump["feature"]] - stump["threshold"]) >= 0.0, 1.0, -1.0)
            scores += alpha * pred
        return self.classes_[(scores >= 0.0).astype(int)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) > 1.2).astype(int)
    clf = AdaBoostClassifier(n_estimators=25).fit(X, y)
    print("AdaBoost acc:", float(np.mean(clf.predict(X) == y)))
