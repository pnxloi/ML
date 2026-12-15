import heapq
import numpy as np
from algorithms.base import BaseEstimator, PredictorMixin


# Thuật toán XGBoost sử dụng khai triển Taylor bậc 2 (g, h) và điều chuẩn lá (reg_lambda, gamma).
class XGBoost(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, tốc độ học, độ sâu, phạt L2 reg_lambda và phạt cấu trúc gamma.
    def __init__(self, n_estimators=30, learning_rate=0.1, max_depth=3, reg_lambda=1.0, gamma=0.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.base_score_ = 0.0
        self.trees_ = []

    # Tính độ lợi phân tách bậc 2 theo công thức XGBoost.
    def _gain(self, G_l, H_l, G_r, H_r):
        lam = self.reg_lambda
        G, H = G_l + G_r, H_l + H_r
        return 0.5 * (G_l ** 2 / (H_l + lam) + G_r ** 2 / (H_r + lam) - G ** 2 / (H + lam)) - self.gamma

    # Xây dựng đệ quy một cây bậc 2 tối đa hóa Gain với trọng số lá tối ưu w* = -G / (H + lambda).
    def _build_tree(self, X, g, h, depth):
        G, H = float(np.sum(g)), float(np.sum(h))
        leaf_val = -G / (H + self.reg_lambda)
        if depth >= self.max_depth or X.shape[0] < 2:
            return {"leaf": True, "value": leaf_val}
        best = (None, None, 0.0)
        for j in range(X.shape[1]):
            vals = np.unique(X[:, j])
            if vals.size <= 1:
                continue
            for thr in 0.5 * (vals[:-1] + vals[1:]):
                left = X[:, j] <= thr
                if not np.any(left) or np.all(left):
                    continue
                gain = self._gain(float(np.sum(g[left])), float(np.sum(h[left])), float(np.sum(g[~left])), float(np.sum(h[~left])))
                if gain > best[2]:
                    best = (j, float(thr), gain)
        if best[0] is None:
            return {"leaf": True, "value": leaf_val}
        left = X[:, best[0]] <= best[1]
        return {
            "leaf": False,
            "feature": best[0],
            "threshold": best[1],
            "left": self._build_tree(X[left], g[left], h[left], depth + 1),
            "right": self._build_tree(X[~left], g[~left], h[~left], depth + 1),
        }

    # Huấn luyện chuỗi cây XGBoost cho bài toán hồi quy MSE (g = F - y, h = 1).
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.base_score_ = float(np.mean(y))
        F = np.full(X.shape[0], self.base_score_, dtype=float)
        self.trees_ = []
        for _ in range(self.n_estimators):
            g = F - y
            h = np.ones_like(y)
            tree = self._build_tree(X, g, h, 0)
            F += self.learning_rate * self._predict_tree(tree, X)
            self.trees_.append(tree)
        return self

    # Dự đoán đầu ra của một cây bậc 2 cho tập X.
    @staticmethod
    def _predict_tree(tree, X):
        out = np.empty(X.shape[0], dtype=float)
        for i, x in enumerate(X):
            node = tree
            while not node["leaf"]:
                node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
            out[i] = node["value"]
        return out

    # Dự đoán tổng cộng dồn của toàn bộ mô hình XGBoost.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.base_score_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * self._predict_tree(tree, X)
        return F


# Thuật toán LightGBM kết hợp Histogram Binning, tăng trưởng theo lá (Leaf-wise) và lấy mẫu GOSS.
class LightGBM(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, tốc độ học, số lá tối đa num_leaves, số bin histogram và tỷ lệ GOSS.
    def __init__(self, n_estimators=30, learning_rate=0.1, num_leaves=7, max_bins=16, reg_lambda=1.0, top_rate=0.3, other_rate=0.2, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_bins = max_bins
        self.reg_lambda = reg_lambda
        self.top_rate = top_rate
        self.other_rate = other_rate
        self.random_state = random_state
        self.base_score_ = 0.0
        self.bin_edges_ = []
        self.trees_ = []

    # Lượng tử hóa ma trận X thành các chỉ số thùng histogram rời rạc.
    def _bin_features(self, X, fit=False):
        if fit:
            self.bin_edges_ = [np.unique(np.quantile(X[:, j], np.linspace(0.0, 1.0, self.max_bins + 1)))[1:-1] for j in range(X.shape[1])]
        return np.column_stack([np.digitize(X[:, j], self.bin_edges_[j]) for j in range(X.shape[1])])

    # Lấy mẫu GOSS giữ nhóm gradient lớn và khuếch đại trọng số nhóm ngẫu nhiên còn lại.
    def _goss_sample(self, g, h, rng):
        n = g.size
        a_n = max(1, int(round(self.top_rate * n)))
        order = np.argsort(np.abs(g))[::-1]
        top_idx = order[:a_n]
        rest = order[a_n:]
        b_n = min(rest.size, max(1, int(round(self.other_rate * n))))
        if rest.size == 0:
            return top_idx, g[top_idx], h[top_idx]
        rand_idx = rng.choice(rest, size=b_n, replace=False)
        scale = (1.0 - self.top_rate) / max(self.other_rate, 1e-8)
        idx = np.concatenate([top_idx, rand_idx])
        g_s = np.concatenate([g[top_idx], g[rand_idx] * scale])
        h_s = np.concatenate([h[top_idx], h[rand_idx] * scale])
        return idx, g_s, h_s

    # Tìm phép tách tốt nhất trên biểu đồ histogram của một nút.
    def _best_hist_split(self, B_sub, g_sub, h_sub):
        G_tot, H_tot = float(np.sum(g_sub)), float(np.sum(h_sub))
        lam = self.reg_lambda
        best = (None, None, 0.0)
        for j in range(B_sub.shape[1]):
            bins = np.unique(B_sub[:, j])
            if bins.size <= 1:
                continue
            G_l, H_l = 0.0, 0.0
            for b in bins[:-1]:
                mask = B_sub[:, j] == b
                G_l += float(np.sum(g_sub[mask]))
                H_l += float(np.sum(h_sub[mask]))
                G_r, H_r = G_tot - G_l, H_tot - H_l
                gain = 0.5 * (G_l ** 2 / (H_l + lam) + G_r ** 2 / (H_r + lam) - G_tot ** 2 / (H_tot + lam))
                if gain > best[2]:
                    best = (j, int(b), gain)
        return best

    # Xây dựng một cây LightGBM theo chiến lược Leaf-wise (luôn tách lá có Gain cao nhất).
    def _build_leaf_wise(self, B, g, h):
        root = {"leaf": True, "value": -float(np.sum(g)) / (float(np.sum(h)) + self.reg_lambda)}
        heap = []
        counter = 0

        def push_candidate(node, idx):
            nonlocal counter
            if idx.size < 2:
                return
            j, thr_b, gain = self._best_hist_split(B[idx], g[idx], h[idx])
            if j is not None and gain > 1e-12:
                counter += 1
                heapq.heappush(heap, (-gain, counter, node, idx, j, thr_b))

        push_candidate(root, np.arange(B.shape[0]))
        leaves = 1
        while heap and leaves < self.num_leaves:
            _, _, node, idx, j, thr_b = heapq.heappop(heap)
            left_m = B[idx, j] <= thr_b
            l_idx, r_idx = idx[left_m], idx[~left_m]
            if l_idx.size == 0 or r_idx.size == 0:
                continue
            node["leaf"] = False
            node["feature"] = j
            node["bin_thr"] = thr_b
            node["left"] = {"leaf": True, "value": -float(np.sum(g[l_idx])) / (float(np.sum(h[l_idx])) + self.reg_lambda)}
            node["right"] = {"leaf": True, "value": -float(np.sum(g[r_idx])) / (float(np.sum(h[r_idx])) + self.reg_lambda)}
            leaves += 1
            push_candidate(node["left"], l_idx)
            push_candidate(node["right"], r_idx)
        return root

    # Huấn luyện mô hình LightGBM trên dữ liệu hồi quy (X, y).
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        rng = np.random.default_rng(self.random_state)
        B = self._bin_features(X, fit=True)
        self.base_score_ = float(np.mean(y))
        F = np.full(X.shape[0], self.base_score_, dtype=float)
        self.trees_ = []
        for _ in range(self.n_estimators):
            g = F - y
            h = np.ones_like(y)
            idx, g_s, h_s = self._goss_sample(g, h, rng)
            tree = self._build_leaf_wise(B[idx], g_s, h_s)
            F += self.learning_rate * self._predict_tree(tree, B)
            self.trees_.append(tree)
        return self

    # Dự đoán đầu ra của một cây LightGBM trên ma trận bin B.
    @staticmethod
    def _predict_tree(tree, B):
        out = np.empty(B.shape[0], dtype=float)
        for i, row in enumerate(B):
            node = tree
            while not node["leaf"]:
                node = node["left"] if row[node["feature"]] <= node["bin_thr"] else node["right"]
            out[i] = node["value"]
        return out

    # Dự đoán đầu ra tổng hợp cho dữ liệu mới X.
    def predict(self, X):
        B = self._bin_features(np.asarray(X, dtype=float), fit=False)
        F = np.full(B.shape[0], self.base_score_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * self._predict_tree(tree, B)
        return F


# Thuật toán CatBoost sử dụng cây đối xứng (Oblivious Trees) cùng điều kiện chia chung cho toàn tầng.
class CatBoost(BaseEstimator, PredictorMixin):
    # Khởi tạo số cây, tốc độ học, độ sâu cây đối xứng và hệ số phạt L2 trên lá.
    def __init__(self, n_estimators=30, learning_rate=0.1, depth=3, l2_leaf_reg=3.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.base_score_ = 0.0
        self.trees_ = []

    # Xây dựng một cây đối xứng độ sâu depth lưu danh sách điều kiện tầng và mảng 2^depth giá trị lá.
    def _build_oblivious_tree(self, X, g, h):
        n = X.shape[0]
        leaf_ids = np.zeros(n, dtype=int)
        splits = []
        for level in range(self.depth):
            n_leaves = 1 << level
            best = (0, 0.0, -np.inf)
            for j in range(X.shape[1]):
                vals = np.unique(X[:, j])
                if vals.size <= 1:
                    continue
                for thr in 0.5 * (vals[:-1] + vals[1:]):
                    bit = (X[:, j] > thr).astype(int)
                    cand_ids = (leaf_ids << 1) | bit
                    score = 0.0
                    for lid in range(n_leaves * 2):
                        m = cand_ids == lid
                        if np.any(m):
                            G = float(np.sum(g[m]))
                            H = float(np.sum(h[m]))
                            score += (G ** 2) / (H + self.l2_leaf_reg)
                    if score > best[2]:
                        best = (j, float(thr), score)
            splits.append((best[0], best[1]))
            leaf_ids = (leaf_ids << 1) | (X[:, best[0]] > best[1]).astype(int)

        leaf_values = np.zeros(1 << self.depth, dtype=float)
        for lid in range(1 << self.depth):
            m = leaf_ids == lid
            if np.any(m):
                leaf_values[lid] = -float(np.sum(g[m])) / (float(np.sum(h[m])) + self.l2_leaf_reg)
        return {"splits": splits, "leaf_values": leaf_values}

    # Suy luận vector hóa bằng chỉ số bitmask trên cây đối xứng.
    @staticmethod
    def _predict_tree(tree, X):
        leaf_ids = np.zeros(X.shape[0], dtype=int)
        for j, thr in tree["splits"]:
            leaf_ids = (leaf_ids << 1) | (X[:, j] > thr).astype(int)
        return tree["leaf_values"][leaf_ids]

    # Huấn luyện chuỗi cây đối xứng CatBoost trên bài toán hồi quy.
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.base_score_ = float(np.mean(y))
        F = np.full(X.shape[0], self.base_score_, dtype=float)
        self.trees_ = []
        for _ in range(self.n_estimators):
            tree = self._build_oblivious_tree(X, F - y, np.ones_like(y))
            F += self.learning_rate * self._predict_tree(tree, X)
            self.trees_.append(tree)
        return self

    # Dự đoán đầu ra tổng hợp cho dữ liệu X.
    def predict(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape[0], self.base_score_, dtype=float)
        for tree in self.trees_:
            F += self.learning_rate * self._predict_tree(tree, X)
        return F


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, size=(60, 2))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2
    for cls in (XGBoost, LightGBM, CatBoost):
        m = cls(n_estimators=25).fit(X, y)
        print(cls.__name__, "MSE:", round(float(np.mean((m.predict(X) - y) ** 2)), 4))
