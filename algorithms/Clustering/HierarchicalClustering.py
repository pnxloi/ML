import numpy as np
from algorithms.base import BaseEstimator, ClusterMixin
from algorithms.utils import pairwise_dists


# Phân cụm phân cấp tích tụ (Agglomerative Clustering) hỗ trợ Single, Complete, Average và Ward Linkage.
class AgglomerativeClustering(BaseEstimator, ClusterMixin):
    # Khởi tạo số cụm đích và tiêu chí liên kết ('single', 'complete', 'average', 'ward').
    def __init__(self, n_clusters=2, linkage="ward"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None
        self.linkage_matrix_ = None

    # Cập nhật khoảng cách giữa cụm mới gộp (A U B) và cụm C bằng công thức đệ quy Lance-Williams.
    def _lance_williams(self, d_ac, d_bc, d_ab, n_a, n_b, n_c):
        if self.linkage == "single":
            return min(d_ac, d_bc)
        if self.linkage == "complete":
            return max(d_ac, d_bc)
        if self.linkage == "average":
            return (n_a * d_ac + n_b * d_bc) / (n_a + n_b)
        if self.linkage == "ward":
            val = ((n_a + n_c) * d_ac ** 2 + (n_b + n_c) * d_bc ** 2 - n_c * d_ab ** 2) / (n_a + n_b + n_c)
            return float(np.sqrt(max(val, 0.0)))
        raise ValueError(f"Linkage không hỗ trợ: {self.linkage}")

    # Hợp nhất tuần tự cặp cụm gần nhất xây dựng cây phân cấp và cắt tại n_clusters cụm.
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        D = pairwise_dists(X)
        np.fill_diagonal(D, np.inf)
        clusters = {i: [i] for i in range(n)}
        dists = {(i, j): float(D[i, j]) for i in range(n) for j in range(i + 1, n)}
        history = []
        next_id = n

        while len(clusters) > self.n_clusters:
            ids = sorted(clusters.keys())
            best_pair, best_d = None, np.inf
            for i_pos, a in enumerate(ids):
                for b in ids[i_pos + 1 :]:
                    d = dists[(a, b)]
                    if d < best_d:
                        best_d, best_pair = d, (a, b)
            a, b = best_pair
            n_a, n_b = len(clusters[a]), len(clusters[b])
            merged = clusters.pop(a) + clusters.pop(b)
            history.append([a, b, best_d, len(merged)])
            for c in list(clusters.keys()):
                d_ac = dists.pop((min(a, c), max(a, c)))
                d_bc = dists.pop((min(b, c), max(b, c)))
                dists[(c, next_id)] = self._lance_williams(d_ac, d_bc, best_d, n_a, n_b, len(clusters[c]))
            dists.pop((a, b), None)
            clusters[next_id] = merged
            next_id += 1

        labels = np.zeros(n, dtype=int)
        for cid, members in enumerate(clusters.values()):
            labels[members] = cid
        self.labels_ = labels
        self.linkage_matrix_ = np.array(history)
        return self


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 0.3, (15, 2)), rng.normal(2, 0.3, (15, 2))])
    print("Agglomerative:", np.bincount(AgglomerativeClustering(2, "ward").fit_predict(X)))
