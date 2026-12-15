import copy
import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Thuật toán Self-Training lặp gán nhãn giả cho các mẫu chưa nhãn có độ tin cậy vượt ngưỡng threshold.
class SelfTrainingClassifier(BaseEstimator, PredictorMixin):
    # Khởi tạo bộ phân loại cơ sở (có predict_proba), ngưỡng tin cậy, số vòng lặp và giới hạn k_best mỗi vòng.
    def __init__(self, base_estimator, threshold=0.85, max_iters=10, k_best=None):
        self.base_estimator = base_estimator
        self.threshold = threshold
        self.max_iters = max_iters
        self.k_best = k_best
        self.estimator_ = None
        self.transduction_ = None

    # Huấn luyện lặp mở rộng tập có nhãn (y != -1) bằng các dự đoán tự tin cao trên tập chưa nhãn (y == -1).
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y_work = np.array(y, copy=True)
        for _ in range(self.max_iters):
            labeled = y_work != -1
            unlabeled = ~labeled
            model = copy.deepcopy(self.base_estimator).fit(X[labeled], y_work[labeled])
            self.estimator_ = model
            if not np.any(unlabeled):
                break
            proba = model.predict_proba(X[unlabeled])
            conf = np.max(proba, axis=1)
            pred_cls = model.classes_[np.argmax(proba, axis=1)] if hasattr(model, "classes_") else np.argmax(proba, axis=1)
            unlab_idx = np.where(unlabeled)[0]
            qualified = np.where(conf >= self.threshold)[0]
            if qualified.size == 0:
                break
            if self.k_best is not None and qualified.size > self.k_best:
                top_local = qualified[np.argsort(conf[qualified])[::-1][: self.k_best]]
                qualified = top_local
            y_work[unlab_idx[qualified]] = pred_cls[qualified]

        self.transduction_ = y_work
        return self

    # Dự đoán nhãn lớp bằng bộ phân loại cơ sở đã tinh chỉnh.
    def predict(self, X):
        return self.estimator_.predict(X)


# Bộ huấn luyện Pseudo-Labeling (Lee 2013) với lịch tăng dần trọng số alpha(t) chống lệch sớm.
class PseudoLabelingTrainer:
    # Khởi tạo mô hình có train_step và predict_proba/forward, ngưỡng tin cậy và lịch ramp-up [t1, t2].
    def __init__(self, model, threshold=0.9, alpha_max=1.0, t1=5, t2=30):
        self.model = model
        self.threshold = threshold
        self.alpha_max = alpha_max
        self.t1 = t1
        self.t2 = t2

    # Tính hệ số trọng số alpha(t) tăng tuyến tính từ 0 đến alpha_max trong đoạn [t1, t2].
    def alpha_schedule(self, epoch):
        if epoch < self.t1:
            return 0.0
        if epoch >= self.t2:
            return self.alpha_max
        return self.alpha_max * (epoch - self.t1) / max(self.t2 - self.t1, 1)

    # Thực hiện một bước huấn luyện kết hợp mẫu có nhãn và các mẫu nhãn giả vượt ngưỡng tin cậy.
    def train_epoch(self, X_labeled, y_labeled, X_unlabeled, epoch):
        loss_sup = self.model.train_step(X_labeled, y_labeled)
        alpha = self.alpha_schedule(epoch)
        if alpha <= 0.0 or X_unlabeled.shape[0] == 0:
            return loss_sup
        logits = self.model.forward(X_unlabeled, training=False)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        conf = np.max(probs, axis=1)
        mask = conf >= self.threshold
        if not np.any(mask):
            return loss_sup
        pseudo_y = np.argmax(probs[mask], axis=1)
        X_comb = np.vstack([X_labeled, X_unlabeled[mask]])
        y_comb = np.concatenate([y_labeled, pseudo_y])
        return self.model.train_step(X_comb, y_comb)


if __name__ == "__main__":
    from algorithms.Classification.LogisticRegression import LogisticRegression
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.6, (25, 2)), rng.normal(2, 0.6, (25, 2))])
    y_true = np.array([0] * 25 + [1] * 25)
    y_semi = np.full(50, -1)
    y_semi[[0, 1, 2, 25, 26, 27]] = y_true[[0, 1, 2, 25, 26, 27]]
    st = SelfTrainingClassifier(LogisticRegression(), threshold=0.8).fit(X, y_semi)
    print("SelfTraining acc:", float(np.mean(st.predict(X) == y_true)))
