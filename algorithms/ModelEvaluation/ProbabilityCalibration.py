import numpy as np
from algorithms.base import BaseEstimator
from algorithms.utils import sigmoid


# Hiệu chỉnh xác suất tham số Platt Scaling bằng hồi quy Logistic 1D kèm làm mịn mục tiêu Bayes.
class PlattScaling(BaseEstimator):
    # Khởi tạo tốc độ học, số vòng lặp tối đa và cờ làm mịn mục tiêu chống overfitting.
    def __init__(self, lr=0.1, max_iters=1000, smooth_targets=True):
        self.lr = lr
        self.max_iters = max_iters
        self.smooth_targets = smooth_targets
        self.A_ = 1.0
        self.B_ = 0.0

    # Ước lượng (A, B) cực tiểu hóa Binary Cross-Entropy trên điểm số thô scores.
    def fit(self, scores, y):
        s = np.asarray(scores, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        if self.smooth_targets:
            n_pos = float(np.sum(y_arr == 1.0))
            n_neg = float(np.sum(y_arr == 0.0))
            t = np.where(y_arr == 1.0, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
        else:
            t = y_arr

        A, B = 1.0, 0.0
        for _ in range(self.max_iters):
            p = sigmoid(A * s + B)
            diff = p - t
            A -= self.lr * float(np.mean(diff * s))
            B -= self.lr * float(np.mean(diff))
        self.A_, self.B_ = A, B
        return self

    # Chuyển đổi điểm số thô thành xác suất đã hiệu chỉnh trong (0, 1).
    def predict_proba(self, scores):
        return sigmoid(self.A_ * np.asarray(scores, dtype=float) + self.B_)


# Hiệu chỉnh xác suất phi tham số Isotonic Regression dùng thuật toán Pool Adjacent Violators (PAVA).
class IsotonicCalibration(BaseEstimator):
    # Khởi tạo giới hạn khoảng đầu ra [y_min, y_max].
    def __init__(self, y_min=0.0, y_max=1.0):
        self.y_min = y_min
        self.y_max = y_max
        self.x_thresholds_ = None
        self.y_calibrated_ = None

    # Tìm hàm bậc thang đơn điệu không giảm cực tiểu hóa tổng bình phương sai số bằng PAVA.
    def fit(self, scores, y):
        s = np.asarray(scores, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        order = np.argsort(s)
        s, y_arr = s[order], y_arr[order]

        blocks = []
        for x_i, y_i in zip(s, y_arr):
            blocks.append([float(y_i), 1.0, float(x_i), float(x_i)])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks[-1]
                b1[0] += b2[0]
                b1[1] += b2[1]
                b1[3] = b2[3]

        xs, ys = [], []
        for sum_y, cnt, x_lo, x_hi in blocks:
            val = float(np.clip(sum_y / cnt, self.y_min, self.y_max))
            xs.extend([x_lo, x_hi])
            ys.extend([val, val])
        self.x_thresholds_ = np.array(xs)
        self.y_calibrated_ = np.array(ys)
        return self

    # Nội suy tuyến tính từng đoạn ánh xạ điểm số mới sang xác suất đã hiệu chỉnh.
    def predict_proba(self, scores):
        return np.interp(np.asarray(scores, dtype=float), self.x_thresholds_, self.y_calibrated_)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    s = np.linspace(-3, 3, 60)
    y = (rng.random(60) < sigmoid(1.5 * s - 0.5)).astype(int)
    platt = PlattScaling().fit(s, y)
    iso = IsotonicCalibration().fit(s, y)
    print("Platt:", np.round(platt.predict_proba([-2, 0, 2]), 3), "Isotonic:", np.round(iso.predict_proba([-2, 0, 2]), 3))
