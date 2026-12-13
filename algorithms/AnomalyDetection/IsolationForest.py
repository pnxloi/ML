import numpy as np


# Một cây cô lập nhị phân ngẫu nhiên (iTree) chia không gian bằng đặc trưng và ngưỡng rút đều ngẫu nhiên.
class IsolationTree:
    # Khởi tạo giới hạn chiều cao cây height_limit = ceil(log2(psi)).
    def __init__(self, height_limit):
        self.height_limit = height_limit
        self.root_ = None

    # Xây dựng đệ quy cây cô lập cho tới khi nút còn <= 1 điểm, tất cả điểm trùng nhau hoặc đạt height_limit.
    def fit(self, X, rng):
        # Hướng dẫn:
        # 1. Nếu len(X) <= 1 hoặc depth >= height_limit hoặc min == max trên mọi cột: trả về nút lá lưu size = len(X).
        # 2. Chọn ngẫu nhiên 1 cột q và 1 ngưỡng p ~ Uniform(min(X[:, q]), max(X[:, q])).
        # 3. Tách X trái (X[:, q] < p) và phải (X[:, q] >= p), đệ quy xây hai cây con.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính chiều dài đường đi h(x) từ gốc tới lá cộng phần bù ước lượng c(size) nếu dừng sớm.
    def path_length(self, x):
        # Hướng dẫn:
        # 1. Duyệt cây từ gốc tới lá đếm số cạnh e; cộng c(node.size) nếu node.size > 1.
        raise NotImplementedError("Hãy tự cài đặt hàm path_length tại đây")


# Thuật toán Isolation Forest phát hiện bất thường dựa trên độ dài đường đi cô lập trung bình E[h(x)].
class IsolationForest:
    # Khởi tạo số cây n_estimators, kích thước mẫu con max_samples (psi=256) và tỷ lệ bất thường contamination.
    def __init__(self, n_estimators=100, max_samples=256, contamination=0.1, random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.trees_ = []
        self.threshold_ = None

    # Tính kỳ vọng chiều dài tìm kiếm thất bại của cây BST c(n) = 2*H(n-1) - 2*(n-1)/n.
    @staticmethod
    def _average_path_length(n):
        # Hướng dẫn:
        # 1. Nếu n <= 1 trả về 0.0; n == 2 trả về 1.0.
        # 2. Ngược lại dùng xấp xỉ Harmonic H(n-1) = ln(n-1) + 0.5772156649 rồi tính 2*H(n-1) - 2*(n-1)/n.
        raise NotImplementedError("Hãy tự cài đặt hàm _average_path_length tại đây")

    # Huấn luyện rừng cây cô lập trên các mẫu con không hoàn lại kích thước psi và xác định ngưỡng phân vị.
    def fit(self, X):
        # Hướng dẫn:
        # 1. Đặt psi = min(self.max_samples, len(X)) và height_limit = int(np.ceil(np.log2(max(psi, 2)))).
        # 2. Xây n_estimators cây IsolationTree trên các mẫu con kích thước psi.
        # 3. Tính anomaly_score trên X và đặt self.threshold_ = np.quantile(scores, 1 - self.contamination).
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Tính điểm bất thường chuẩn hóa s(x, psi) = 2^(-E[h(x)] / c(psi)) trong (0, 1].
    def anomaly_score(self, X):
        # Hướng dẫn:
        # 1. Tính chiều dài đường đi trung bình E[h(x)] qua tất cả các cây trong self.trees_.
        # 2. Trả về 2.0 ** (-mean_path_len / self._average_path_length(psi)).
        raise NotImplementedError("Hãy tự cài đặt hàm anomaly_score tại đây")

    # Gán nhãn bất thường (-1) nếu anomaly_score > threshold_, ngược lại bình thường (+1).
    def predict(self, X):
        # Hướng dẫn:
        # 1. Trả về np.where(self.anomaly_score(X) > self.threshold_, -1, 1).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(IsolationTree(8), IsolationForest())
