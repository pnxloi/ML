import heapq
import numpy as np


# Cấu trúc cây KD-Tree phân hoạch không gian theo siêu phẳng vuông góc trục để truy vấn k-NN.
class KDTree:
    # Khởi tạo kích thước tối đa của nút lá.
    def __init__(self, leaf_size=16):
        self.leaf_size = leaf_size
        self.X_ = None
        self.root_ = None

    # Xây dựng cây KD-Tree đệ quy từ ma trận điểm X.
    def build(self, X):
        self.X_ = np.asarray(X, dtype=float)
        self.root_ = self._build_node(np.arange(self.X_.shape[0]), 0)
        return self

    # Phân tách đệ quy tập chỉ số indices tại trung vị theo trục xoay vòng.
    def _build_node(self, indices, depth):
        if indices.size <= self.leaf_size:
            return {"leaf": True, "indices": indices}
        axis = depth % self.X_.shape[1]
        order = indices[np.argsort(self.X_[indices, axis])]
        mid = order.size // 2
        return {
            "leaf": False,
            "axis": axis,
            "split": float(self.X_[order[mid], axis]),
            "left": self._build_node(order[:mid], depth + 1),
            "right": self._build_node(order[mid:], depth + 1),
        }

    # Truy vấn k láng giềng gần nhất cho một điểm x bằng duyệt nhánh ưu tiên và tỉa nhánh.
    def query(self, x, k=1):
        x = np.asarray(x, dtype=float)
        heap = []

        def search(node):
            if node["leaf"]:
                pts = self.X_[node["indices"]]
                dists = np.linalg.norm(pts - x, axis=1)
                for idx, d in zip(node["indices"], dists):
                    if len(heap) < k:
                        heapq.heappush(heap, (-float(d), int(idx)))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-float(d), int(idx)))
                return
            diff = x[node["axis"]] - node["split"]
            first, second = (node["left"], node["right"]) if diff <= 0 else (node["right"], node["left"])
            search(first)
            if len(heap) < k or abs(diff) < -heap[0][0]:
                search(second)

        search(self.root_)
        result = sorted([(-d, idx) for d, idx in heap])
        return np.array([d for d, _ in result]), np.array([idx for _, idx in result], dtype=int)


# Cấu trúc cây Ball Tree phân hoạch không gian bằng các siêu cầu lồng nhau và tỉa nhánh theo bất đẳng thức tam giác.
class BallTree:
    # Khởi tạo kích thước tối đa của nút lá.
    def __init__(self, leaf_size=16):
        self.leaf_size = leaf_size
        self.X_ = None
        self.root_ = None

    # Xây dựng cây Ball Tree đệ quy từ ma trận điểm X.
    def build(self, X):
        self.X_ = np.asarray(X, dtype=float)
        self.root_ = self._build_node(np.arange(self.X_.shape[0]))
        return self

    # Tạo nút siêu cầu chứa tập điểm indices và chia đôi theo trục có biên độ lớn nhất.
    def _build_node(self, indices):
        pts = self.X_[indices]
        center = np.mean(pts, axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)))
        if indices.size <= self.leaf_size:
            return {"leaf": True, "center": center, "radius": radius, "indices": indices}
        axis = int(np.argmax(np.ptp(pts, axis=0)))
        order = indices[np.argsort(pts[:, axis])]
        mid = order.size // 2
        return {
            "leaf": False,
            "center": center,
            "radius": radius,
            "left": self._build_node(order[:mid]),
            "right": self._build_node(order[mid:]),
        }

    # Truy vấn k láng giềng gần nhất sử dụng cận dưới khoảng cách bất đẳng thức tam giác.
    def query(self, x, k=1):
        x = np.asarray(x, dtype=float)
        heap = []

        def search(node):
            lower_bound = max(0.0, float(np.linalg.norm(x - node["center"])) - node["radius"])
            if len(heap) == k and lower_bound >= -heap[0][0]:
                return
            if node["leaf"]:
                dists = np.linalg.norm(self.X_[node["indices"]] - x, axis=1)
                for idx, d in zip(node["indices"], dists):
                    if len(heap) < k:
                        heapq.heappush(heap, (-float(d), int(idx)))
                    elif d < -heap[0][0]:
                        heapq.heapreplace(heap, (-float(d), int(idx)))
                return
            d_left = float(np.linalg.norm(x - node["left"]["center"]))
            d_right = float(np.linalg.norm(x - node["right"]["center"]))
            first, second = (node["left"], node["right"]) if d_left <= d_right else (node["right"], node["left"])
            search(first)
            search(second)

        search(self.root_)
        result = sorted([(-d, idx) for d, idx in heap])
        return np.array([d for d, _ in result]), np.array([idx for _, idx in result], dtype=int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    q = np.array([0.1, -0.2, 0.3])
    kd = KDTree(leaf_size=8).build(X)
    bt = BallTree(leaf_size=8).build(X)
    print("KDTree:", kd.query(q, k=3)[1], "BallTree:", bt.query(q, k=3)[1])
