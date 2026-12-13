import numpy as np


# Bộ phân loại K-Nearest Neighbors hỗ trợ khoảng cách Minkowski và bầu chọn theo trọng số khoảng cách.
class KNNClassifier:
    # Khởi tạo số láng giềng k, bậc Minkowski p (p=2 là Euclidean) và kiểu trọng số ('uniform'/'distance').
    def __init__(self, k=5, p=2, weights="uniform", eps=1e-8):
        self.k = k
        self.p = p
        self.weights = weights
        self.eps = eps
        self.X_train_ = None
        self.y_train_ = None

    # Ghi nhớ dữ liệu huấn luyện (Lazy Learning).
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu X, y vào self.X_train_ và self.y_train_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp bằng bầu chọn đa số (hoặc tổng trọng số 1/(d + eps)) trên k láng giềng gần nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính ma trận khoảng cách giữa X và self.X_train_ theo chuẩn L_p.
        # 2. Dùng np.argpartition lấy k chỉ số nhỏ nhất cho mỗi mẫu truy vấn (nhanh hơn argsort toàn bộ).
        # 3. Tổng hợp phiếu bầu đều hoặc trọng số 1 / (dist + self.eps) và trả về nhãn thắng cuộc.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Bộ hồi quy K-Nearest Neighbors dự đoán bằng trung bình (có trọng số) giá trị mục tiêu của k láng giềng.
class KNNRegressor:
    # Khởi tạo số láng giềng k, bậc Minkowski p và kiểu trọng số ('uniform'/'distance').
    def __init__(self, k=5, p=2, weights="uniform", eps=1e-8):
        self.k = k
        self.p = p
        self.weights = weights
        self.eps = eps
        self.X_train_ = None
        self.y_train_ = None

    # Ghi nhớ tập huấn luyện cho suy luận phi tham số.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Lưu X, y vào self.X_train_ và self.y_train_.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán giá trị liên tục bằng trung bình có trọng số của k láng giềng gần nhất.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tìm k láng giềng gần nhất và khoảng cách tương ứng bằng np.argpartition.
        # 2. Nếu weights == 'uniform': tính np.mean(y_neighbors, axis=1).
        # 3. Nếu weights == 'distance': chuẩn hóa w = 1 / (dist + eps) và tính sum(w * y) / sum(w).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(KNNClassifier(), KNNRegressor())
