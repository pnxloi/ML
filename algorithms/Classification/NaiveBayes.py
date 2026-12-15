import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin
from algorithms.utils import log_sum_exp


# Lớp nền chung xử lý suy luận MAP và chuẩn hóa xác suất trong miền log cho Naive Bayes.
class _BaseNaiveBayes(BaseEstimator, PredictorMixin):
    # Tính log-xác suất đồng thời log P(x, y = c) cho từng lớp.
    def _joint_log_likelihood(self, X):
        raise NotImplementedError

    # Tính phân phối xác suất hậu nghiệm P(y | x) ổn định bằng log-sum-exp.
    def predict_proba(self, X):
        jll = self._joint_log_likelihood(np.asarray(X, dtype=float))
        log_norm = log_sum_exp(jll, axis=1, keepdims=True)
        return np.exp(jll - log_norm)

    # Dự đoán nhãn lớp theo ước lượng MAP.
    def predict(self, X):
        jll = self._joint_log_likelihood(np.asarray(X, dtype=float))
        return self.classes_[np.argmax(jll, axis=1)]


# Gaussian Naive Bayes cho đặc trưng liên tục với làm mịn phương sai var_smoothing.
class GaussianNaiveBayes(_BaseNaiveBayes):
    # Khởi tạo tham số làm mịn phương sai.
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_log_prior_ = None
        self.theta_ = None
        self.var_ = None

    # Ước lượng tiên nghiệm lớp, kỳ vọng và phương sai của từng đặc trưng theo lớp.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k, d = len(self.classes_), X.shape[1]
        self.class_log_prior_ = np.zeros(k)
        self.theta_ = np.zeros((k, d))
        self.var_ = np.zeros((k, d))
        eps = self.var_smoothing * float(np.max(np.var(X, axis=0)) + 1e-12)
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_log_prior_[i] = np.log(X_c.shape[0] / X.shape[0])
            self.theta_[i] = np.mean(X_c, axis=0)
            self.var_[i] = np.var(X_c, axis=0) + eps
        return self

    # Tính log P(y = c) + sum_j log N(x_j | mu_cj, var_cj).
    def _joint_log_likelihood(self, X):
        out = np.zeros((X.shape[0], len(self.classes_)))
        for i in range(len(self.classes_)):
            log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i]))
            quad = -0.5 * np.sum(((X - self.theta_[i]) ** 2) / self.var_[i], axis=1)
            out[:, i] = self.class_log_prior_[i] + log_det + quad
        return out


# Multinomial Naive Bayes cho dữ liệu đếm với làm mịn MAP Dirichlet.
class MultinomialNaiveBayes(_BaseNaiveBayes):
    # Khởi tạo tham số làm mịn alpha (alpha=1.0 là Laplace smoothing).
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    # Ước lượng MAP cho xác suất từng đặc trưng trong mỗi lớp.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k, d = len(self.classes_), X.shape[1]
        self.class_log_prior_ = np.zeros(k)
        self.feature_log_prob_ = np.zeros((k, d))
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_log_prior_[i] = np.log(X_c.shape[0] / X.shape[0])
            counts = np.sum(X_c, axis=0) + self.alpha
            self.feature_log_prob_[i] = np.log(counts / np.sum(counts))
        return self

    # Tính log hậu nghiệm bằng phép nhân ma trận X @ feature_log_prob_.T + class_log_prior_.
    def _joint_log_likelihood(self, X):
        return X @ self.feature_log_prob_.T + self.class_log_prior_


# Bernoulli Naive Bayes cho đặc trưng nhị phân với làm mịn MAP Beta(alpha, alpha).
class BernoulliNaiveBayes(_BaseNaiveBayes):
    # Khởi tạo tham số làm mịn alpha và ngưỡng nhị phân hóa binarize.
    def __init__(self, alpha=1.0, binarize=0.0):
        self.alpha = alpha
        self.binarize = binarize
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.feature_log_neg_prob_ = None

    # Chuyển đổi X sang ma trận nhị phân {0, 1} theo ngưỡng binarize.
    def _binarize(self, X):
        return (X > self.binarize).astype(float) if self.binarize is not None else X

    # Ước lượng xác suất có mặt và vắng mặt của từng đặc trưng theo lớp.
    def fit(self, X, y):
        X = self._binarize(np.asarray(X, dtype=float))
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k, d = len(self.classes_), X.shape[1]
        self.class_log_prior_ = np.zeros(k)
        self.feature_log_prob_ = np.zeros((k, d))
        self.feature_log_neg_prob_ = np.zeros((k, d))
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_log_prior_[i] = np.log(X_c.shape[0] / X.shape[0])
            p = (np.sum(X_c, axis=0) + self.alpha) / (X_c.shape[0] + 2.0 * self.alpha)
            self.feature_log_prob_[i] = np.log(p)
            self.feature_log_neg_prob_[i] = np.log(1.0 - p)
        return self

    # Tính log hậu nghiệm cho cả đặc trưng có mặt và vắng mặt.
    def _joint_log_likelihood(self, X):
        Xb = self._binarize(X)
        return Xb @ self.feature_log_prob_.T + (1.0 - Xb) @ self.feature_log_neg_prob_.T + self.class_log_prior_


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (30, 3)), rng.normal(2, 1, (30, 3))])
    y = np.array([0] * 30 + [1] * 30)
    print("GNB acc:", float(np.mean(GaussianNaiveBayes().fit(X, y).predict(X) == y)))
    Xc = rng.integers(0, 5, size=(40, 4))
    yc = (Xc[:, 0] + Xc[:, 1] > 4).astype(int)
    print("MNB acc:", float(np.mean(MultinomialNaiveBayes().fit(Xc, yc).predict(Xc) == yc)))
    print("BNB acc:", float(np.mean(BernoulliNaiveBayes(binarize=1.5).fit(Xc, yc).predict(Xc) == yc)))
