from collections import deque
import heapq
import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin
from algorithms.utils import pairwise_dists


# Thuật toán phân cụm theo mật độ DBSCAN phát hiện cụm hình dạng tùy ý và điểm nhiễu (-1).
class DBSCAN(BaseEstimator, ClusterMixin):
    # Khởi tạo bán kính lân cận eps và ngưỡng điểm lõi min_samples.
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    # Phân loại Core/Border/Noise và mở rộng cụm liên thông mật độ bằng BFS.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        D = pairwise_dists(X)
        labels = np.full(n, -2, dtype=int)
        cluster_id = 0

        for i in range(n):
            if labels[i] != -2:
                continue
            nbrs = np.where(D[i] <= self.eps)[0]
            if nbrs.size < self.min_samples:
                labels[i] = -1
                continue
            labels[i] = cluster_id
            queue = deque(nbrs.tolist())
            while queue:
                j = queue.popleft()
                if labels[j] == -1:
                    labels[j] = cluster_id
                if labels[j] != -2:
                    continue
                labels[j] = cluster_id
                j_nbrs = np.where(D[j] <= self.eps)[0]
                if j_nbrs.size >= self.min_samples:
                    queue.extend(j_nbrs.tolist())
            cluster_id += 1

        self.labels_ = labels
        return self


# Thuật toán OPTICS tạo thứ tự duyệt theo Reachability Distance xử lý cụm có mật độ biến đổi.
class OPTICS(BaseEstimator):
    # Khởi tạo ngưỡng điểm lõi min_samples và bán kính tối đa max_eps.
    def __init__(self, min_samples=5, max_eps=np.inf):
        self.min_samples = min_samples
        self.max_eps = max_eps
        self.ordering_ = None
        self.reachability_ = None
        self.core_distances_ = None

    # Tính khoảng cách lõi và thứ tự duyệt ưu tiên trên tập dữ liệu X.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        D = pairwise_dists(X)
        core_dist = np.full(n, np.inf)
        for i in range(n):
            in_eps = np.sort(D[i][D[i] <= self.max_eps])
            if in_eps.size >= self.min_samples:
                core_dist[i] = float(in_eps[self.min_samples - 1])

        reach = np.full(n, np.inf)
        processed = np.zeros(n, dtype=bool)
        ordering = []

        for i in range(n):
            if processed[i]:
                continue
            processed[i] = True
            ordering.append(i)
            if not np.isfinite(core_dist[i]):
                continue
            seeds = []
            for o in np.where((D[i] <= self.max_eps) & (~processed))[0]:
                new_r = max(core_dist[i], float(D[i, o]))
                if new_r < reach[o]:
                    reach[o] = new_r
                    heapq.heappush(seeds, (new_r, int(o)))
            while seeds:
                _, p = heapq.heappop(seeds)
                if processed[p]:
                    continue
                processed[p] = True
                ordering.append(p)
                if np.isfinite(core_dist[p]):
                    for o in np.where((D[p] <= self.max_eps) & (~processed))[0]:
                        new_r = max(core_dist[p], float(D[p, o]))
                        if new_r < reach[o]:
                            reach[o] = new_r
                            heapq.heappush(seeds, (new_r, int(o)))

        self.ordering_ = np.array(ordering, dtype=int)
        self.reachability_ = reach
        self.core_distances_ = core_dist
        return self

    # Trích xuất nhãn cụm từ đồ thị Reachability theo ngưỡng cắt eps_cut.
    def extract_clusters(self, eps_cut):
        labels = np.full(self.ordering_.shape[0], -1, dtype=int)
        cid = -1
        for p in self.ordering_:
            if self.reachability_[p] > eps_cut:
                if self.core_distances_[p] <= eps_cut:
                    cid += 1
                    labels[p] = cid
                else:
                    labels[p] = -1
            else:
                labels[p] = cid
        return labels


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.25, (15, 2)), rng.normal(2, 0.25, (15, 2)), [[8.0, 8.0]]])
    print("DBSCAN unique:", np.unique(DBSCAN(eps=0.7, min_samples=4).fit_predict(X)))
    opt = OPTICS(min_samples=4).fit(X)
    print("OPTICS unique:", np.unique(opt.extract_clusters(0.7)))
