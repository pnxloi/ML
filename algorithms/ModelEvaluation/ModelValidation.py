import copy
import numpy as np


# Chiến lược K-Fold Cross-Validation chia tập dữ liệu thành K phần không giao nhau.
class KFoldCV:
    # Khởi tạo số fold K, cờ xáo trộn dữ liệu và seed ngẫu nhiên.
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    # Sinh lần lượt các cặp chỉ số (train_idx, val_idx).
    def split(self, X, y=None, groups=None):
        n = np.asarray(X).shape[0]
        idx = np.arange(n)
        if self.shuffle:
            idx = np.random.default_rng(self.random_state).permutation(n)
        folds = np.array_split(idx, self.n_splits)
        for k in range(self.n_splits):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != k])
            yield tr_idx, val_idx


# Chiến lược Stratified K-Fold bảo toàn tỷ lệ phân bố các lớp trong từng fold.
class StratifiedKFoldCV:
    # Khởi tạo số fold K, cờ xáo trộn và seed ngẫu nhiên.
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    # Chia đều chỉ số từng lớp riêng biệt vào K fold rồi yield (train_idx, val_idx).
    def split(self, X, y, groups=None):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        folds = [[] for _ in range(self.n_splits)]
        for c in np.unique(y):
            c_idx = np.where(y == c)[0]
            if self.shuffle:
                c_idx = rng.permutation(c_idx)
            for i, sample_idx in enumerate(c_idx):
                folds[i % self.n_splits].append(int(sample_idx))
        folds = [np.array(f, dtype=int) for f in folds]
        for k in range(self.n_splits):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != k])
            yield tr_idx, val_idx


# Chiến lược Group K-Fold đảm bảo mọi mẫu cùng một nhóm không xuất hiện đồng thời ở train và validation.
class GroupKFoldCV:
    # Khởi tạo số fold K.
    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    # Phân bổ nguyên vẹn từng nhóm vào K fold sao cho số mẫu cân bằng nhất.
    def split(self, X, y=None, groups=None):
        groups = np.asarray(groups)
        uniq, counts = np.unique(groups, return_counts=True)
        order = uniq[np.argsort(counts)[::-1]]
        fold_sizes = np.zeros(self.n_splits, dtype=int)
        fold_lists = [[] for _ in range(self.n_splits)]
        for g in order:
            idx = np.where(groups == g)[0]
            target = int(np.argmin(fold_sizes))
            fold_lists[target].extend(idx.tolist())
            fold_sizes[target] += idx.size
        folds = [np.array(f, dtype=int) for f in fold_lists]
        for k in range(self.n_splits):
            val_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j != k])
            yield tr_idx, val_idx


# Chiến lược TimeSeriesSplit cửa sổ mở rộng tôn trọng thứ tự thời gian kèm khoảng cách gap chống rò rỉ.
class TimeSeriesSplitCV:
    # Khởi tạo số lần chia, giới hạn cửa sổ huấn luyện tối đa và khoảng cách gap.
    def __init__(self, n_splits=5, max_train_size=None, gap=0):
        self.n_splits = n_splits
        self.max_train_size = max_train_size
        self.gap = gap

    # Sinh lần lượt các cặp (train_idx, val_idx) theo chiều thời gian tăng dần.
    def split(self, X, y=None, groups=None):
        n = np.asarray(X).shape[0]
        test_size = n // (self.n_splits + 1)
        for k in range(1, self.n_splits + 1):
            val_start = k * test_size
            train_end = max(0, val_start - self.gap)
            train_start = 0 if self.max_train_size is None else max(0, train_end - self.max_train_size)
            yield np.arange(train_start, train_end), np.arange(val_start, min(val_start + test_size, n))


# Kiểm định chéo lồng nhau (Nested CV) tách biệt đánh giá tổng quát (Outer) và chọn siêu tham số (Inner).
class NestedCrossValidation:
    # Khởi tạo bộ chia outer_cv, inner_cv và hàm chấm điểm scorer(y_true, y_pred).
    def __init__(self, outer_cv, inner_cv, scorer):
        self.outer_cv = outer_cv
        self.inner_cv = inner_cv
        self.scorer = scorer

    # Đánh giá không chệch quy trình chọn mô hình qua các Outer Folds.
    def evaluate(self, X, y, model_factory, param_list):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        outer_scores = []
        for tr_out, te_out in self.outer_cv.split(X, y):
            best_params, best_inner = None, -np.inf
            for params in param_list:
                inner_scores = []
                for tr_in, va_in in self.inner_cv.split(X[tr_out], y[tr_out]):
                    m = model_factory(**params).fit(X[tr_out][tr_in], y[tr_out][tr_in])
                    inner_scores.append(self.scorer(y[tr_out][va_in], m.predict(X[tr_out][va_in])))
                mean_in = float(np.mean(inner_scores))
                if mean_in > best_inner:
                    best_inner, best_params = mean_in, params
            final_m = model_factory(**best_params).fit(X[tr_out], y[tr_out])
            outer_scores.append(float(self.scorer(y[te_out], final_m.predict(X[te_out]))))
        return np.array(outer_scores)


if __name__ == "__main__":
    X = np.arange(20)[:, None]
    y = np.array([0] * 10 + [1] * 10)
    groups = np.repeat(np.arange(5), 4)
    print("KFold:", len(list(KFoldCV(4).split(X))))
    print("Stratified:", [int(np.sum(y[v])) for _, v in StratifiedKFoldCV(5).split(X, y)])
    print("GroupKFold:", len(list(GroupKFoldCV(5).split(X, y, groups))))
    print("TimeSeries:", [(len(tr), len(va)) for tr, va in TimeSeriesSplitCV(3).split(X)])
