import numpy as np
from algorithms.utils import pairwise_dists


# Sinh mẫu tổng hợp cho lớp thiểu số bằng nội suy tuyến tính dọc đoạn nối k láng giềng (SMOTE).
class SMOTE:
    # Khởi tạo số láng giềng k, tỷ lệ mục tiêu so với lớp đa số và seed ngẫu nhiên.
    def __init__(self, k_neighbors=5, sampling_strategy=1.0, random_state=None):
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    # Sinh thêm mẫu thiểu số tổng hợp và trả về (X_resampled, y_resampled).
    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        min_cls = classes[np.argmin(counts)]
        maj_count = int(np.max(counts))
        X_min = X[y == min_cls]
        n_syn = max(0, int(round(maj_count * self.sampling_strategy)) - X_min.shape[0])
        if n_syn == 0 or X_min.shape[0] < 2:
            return X.copy(), y.copy()

        k = min(self.k_neighbors, X_min.shape[0] - 1)
        dists = pairwise_dists(X_min)
        np.fill_diagonal(dists, np.inf)
        nn_idx = np.argsort(dists, axis=1)[:, :k]

        src_idx = rng.integers(0, X_min.shape[0], size=n_syn)
        nbr_choice = rng.integers(0, k, size=n_syn)
        nbr_idx = nn_idx[src_idx, nbr_choice]
        lam = rng.random((n_syn, 1))
        X_syn = X_min[src_idx] + lam * (X_min[nbr_idx] - X_min[src_idx])
        y_syn = np.full(n_syn, min_cls, dtype=y.dtype)
        return np.vstack([X, X_syn]), np.concatenate([y, y_syn])


# Sinh mẫu thích nghi ADASYN tập trung vào các mẫu thiểu số khó gần biên quyết định.
class ADASYN:
    # Khởi tạo số láng giềng k và seed ngẫu nhiên.
    def __init__(self, k_neighbors=5, random_state=None):
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    # Phân bổ số lượng mẫu sinh tỷ lệ với mật độ láng giềng lớp đa số quanh từng mẫu thiểu số.
    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        min_cls = classes[np.argmin(counts)]
        n_min = int(np.min(counts))
        G = int(np.max(counts)) - n_min
        if G <= 0 or n_min < 2:
            return X.copy(), y.copy()

        min_indices = np.where(y == min_cls)[0]
        X_min = X[min_indices]
        k_all = min(self.k_neighbors, X.shape[0] - 1)
        dists_all = pairwise_dists(X_min, X)
        for row, orig_i in enumerate(min_indices):
            dists_all[row, orig_i] = np.inf
        nn_all = np.argsort(dists_all, axis=1)[:, :k_all]
        r = np.mean(y[nn_all] != min_cls, axis=1)
        r_sum = np.sum(r)
        if r_sum == 0.0:
            return X.copy(), y.copy()
        g_counts = np.round((r / r_sum) * G).astype(int)

        k_min = min(self.k_neighbors, n_min - 1)
        dists_min = pairwise_dists(X_min)
        np.fill_diagonal(dists_min, np.inf)
        nn_min = np.argsort(dists_min, axis=1)[:, :k_min]

        syn_list = []
        for i, count in enumerate(g_counts):
            if count <= 0:
                continue
            nbrs = nn_min[i, rng.integers(0, k_min, size=count)]
            lam = rng.random((count, 1))
            syn_list.append(X_min[i] + lam * (X_min[nbrs] - X_min[i]))
        if not syn_list:
            return X.copy(), y.copy()
        X_syn = np.vstack(syn_list)
        y_syn = np.full(X_syn.shape[0], min_cls, dtype=y.dtype)
        return np.vstack([X, X_syn]), np.concatenate([y, y_syn])


# Giảm mẫu lớp đa số bằng cách loại bỏ các cặp Tomek Links trên biên quyết định.
class TomekLinks:
    # Khởi tạo chiến lược loại bỏ ('majority' hoặc 'all').
    def __init__(self, sampling_strategy="majority"):
        self.sampling_strategy = sampling_strategy

    # Phát hiện cặp láng giềng gần nhất đối xứng khác nhãn và lọc mẫu theo chiến lược.
    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        maj_cls = classes[np.argmax(counts)]
        dists = pairwise_dists(X)
        np.fill_diagonal(dists, np.inf)
        nn = np.argmin(dists, axis=1)
        keep = np.ones(X.shape[0], dtype=bool)
        for i in range(X.shape[0]):
            j = nn[i]
            if nn[j] == i and y[i] != y[j]:
                if self.sampling_strategy == "all" or y[i] == maj_cls:
                    keep[i] = False
        return X[keep], y[keep]


# Làm sạch biên bằng Edited Nearest Neighbors (ENN) loại mẫu lớp đa số bất đồng với k láng giềng.
class EditedNearestNeighbors:
    # Khởi tạo số láng giềng k và quy tắc lọc ('mode' hoặc 'all').
    def __init__(self, n_neighbors=3, kind_sel="mode"):
        self.n_neighbors = n_neighbors
        self.kind_sel = kind_sel

    # Giữ nguyên lớp thiểu số và lọc các mẫu lớp đa số không khớp nhãn lân cận.
    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        maj_cls = classes[np.argmax(counts)]
        k = min(self.n_neighbors, X.shape[0] - 1)
        dists = pairwise_dists(X)
        np.fill_diagonal(dists, np.inf)
        nn = np.argsort(dists, axis=1)[:, :k]
        keep = np.ones(X.shape[0], dtype=bool)
        for i in range(X.shape[0]):
            if y[i] != maj_cls:
                continue
            nbr_labels = y[nn[i]]
            if self.kind_sel == "all":
                keep[i] = np.all(nbr_labels == y[i])
            else:
                vals, cnts = np.unique(nbr_labels, return_counts=True)
                keep[i] = vals[np.argmax(cnts)] == y[i]
        return X[keep], y[keep]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (20, 2)), rng.normal(2, 1, (6, 2))])
    y = np.array([0] * 20 + [1] * 6)
    print("SMOTE:", SMOTE(k_neighbors=3, random_state=0).fit_resample(X, y)[0].shape)
    print("ADASYN:", ADASYN(k_neighbors=3, random_state=0).fit_resample(X, y)[0].shape)
    print("Tomek:", TomekLinks().fit_resample(X, y)[0].shape)
    print("ENN:", EditedNearestNeighbors().fit_resample(X, y)[0].shape)
