import numpy as np


# Sinh mẫu tổng hợp cho lớp thiểu số bằng nội suy tuyến tính dọc đoạn nối k láng giềng (SMOTE).
class SMOTE:
    # Khởi tạo số láng giềng k, tỷ lệ lấy mẫu mong muốn và seed ngẫu nhiên.
    def __init__(self, k_neighbors=5, sampling_strategy=1.0, random_state=None):
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    # Tìm chỉ số k láng giềng gần nhất cùng thuộc lớp thiểu số.
    def _find_minority_neighbors(self, X_min):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách Euclidean đôi một giữa các mẫu trong X_min.
        # 2. Đặt đường chéo bằng np.inf để bỏ qua chính mẫu đó.
        # 3. Dùng np.argsort lấy k chỉ số gần nhất cho mỗi mẫu.
        raise NotImplementedError("Hãy tự cài đặt hàm _find_minority_neighbors tại đây")

    # Sinh thêm mẫu thiểu số tổng hợp và trả về (X_resampled, y_resampled).
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Xác định lớp thiểu số và số lượng mẫu cần sinh N_syn theo sampling_strategy.
        # 2. Tìm k láng giềng cùng lớp thiểu số bằng _find_minority_neighbors.
        # 3. Với mỗi mẫu cần sinh: chọn mẫu x_i, chọn ngẫu nhiên 1 láng giềng x_nn,
        #    rút lambda ~ Uniform(0, 1) và tạo x_new = x_i + lambda * (x_nn - x_i).
        # 4. Ghép X_syn vào X và nhãn tương ứng vào y rồi trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


# Sinh mẫu thích nghi tập trung vào vùng biên khó phân loại (ADASYN).
class ADASYN:
    # Khởi tạo số láng giềng k (tính trên toàn tập X) và seed ngẫu nhiên.
    def __init__(self, k_neighbors=5, random_state=None):
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    # Phân bổ số lượng mẫu sinh tỷ lệ với mật độ láng giềng lớp đa số quanh từng mẫu thiểu số.
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Xác định lớp thiểu số, lớp đa số và tổng số mẫu cần sinh G = N_maj - N_min.
        # 2. Với mỗi mẫu thiểu số x_i, tìm k láng giềng gần nhất trên toàn tập X và tính tỷ lệ r_i = Delta_i / k.
        # 3. Chuẩn hóa phân phối r_hat_i = r_i / sum(r), tính g_i = round(r_hat_i * G).
        # 4. Với mỗi x_i, sinh g_i mẫu nội suy với láng giềng cùng lớp thiểu số và ghép trả về.
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


# Giảm mẫu lớp đa số bằng cách phát hiện và loại bỏ các cặp Tomek Links trên biên quyết định.
class TomekLinks:
    # Khởi tạo chiến lược loại bỏ ('majority' hoặc 'all').
    def __init__(self, sampling_strategy="majority"):
        self.sampling_strategy = sampling_strategy

    # Tìm các cặp khác nhãn là láng giềng gần nhất bậc 1 của nhau rồi loại bỏ theo chiến lược.
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Tính láng giềng gần nhất bậc 1 nn[i] cho mọi điểm i trong X.
        # 2. Cặp (i, j) là Tomek Link nếu nn[i] == j, nn[j] == i và y[i] != y[j].
        # 3. Loại bỏ các chỉ số thuộc lớp đa số (hoặc cả hai) trong các cặp Tomek Links.
        # 4. Trả về (X_cleaned, y_cleaned).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


# Làm sạch biên bằng Edited Nearest Neighbors (ENN): loại mẫu lớp đa số bất đồng với k láng giềng.
class EditedNearestNeighbors:
    # Khởi tạo số láng giềng k và quy tắc lọc ('mode' hoặc 'all').
    def __init__(self, n_neighbors=3, kind_sel="mode"):
        self.n_neighbors = n_neighbors
        self.kind_sel = kind_sel

    # Loại bỏ các mẫu lớp đa số không khớp nhãn đa số của k láng giềng gần nhất.
    def fit_resample(self, X, y):
        # Hướng dẫn:
        # 1. Với mỗi mẫu x_i thuộc lớp đa số, tìm k láng giềng gần nhất (không tính chính nó).
        # 2. Nếu kind_sel == 'mode': giữ lại nếu y_i trùng nhãn phổ biến nhất của k láng giềng.
        #    Nếu kind_sel == 'all': giữ lại chỉ khi toàn bộ k láng giềng đều cùng nhãn y_i.
        # 3. Giữ nguyên lớp thiểu số và trả về (X[keep_mask], y[keep_mask]).
        raise NotImplementedError("Hãy tự cài đặt hàm fit_resample tại đây")


if __name__ == "__main__":
    print(SMOTE(), ADASYN(), TomekLinks(), EditedNearestNeighbors())
