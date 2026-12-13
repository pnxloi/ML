import numpy as np


# Mô hình Random Forest cho phân loại (Bagging + Feature Subsampling + đánh giá Out-of-Bag).
class RandomForestClassifier:
    # Khởi tạo số cây, max_depth, số đặc trưng con max_features ('sqrt' mặc định), cờ OOB và seed.
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, max_features="sqrt", oob_score=False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.oob_score = oob_score
        self.random_state = random_state
        self.trees_ = []
        self.oob_score_ = None

    # Lấy mẫu Bootstrap có hoàn lại và trả về cặp chỉ số (in_bag_idx, oob_idx).
    def _bootstrap_indices(self, n_samples, rng):
        # Hướng dẫn:
        # 1. Rút n_samples chỉ số ngẫu nhiên có hoàn lại bằng rng.integers(0, n_samples, size=n_samples).
        # 2. Tìm tập chỉ số Out-of-Bag không xuất hiện trong mẫu Bootstrap (~36.8% dữ liệu).
        raise NotImplementedError("Hãy tự cài đặt hàm _bootstrap_indices tại đây")

    # Huấn luyện n_estimators cây CART ngẫu nhiên hóa đặc trưng tại mỗi nút phân tách.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Với mỗi cây m = 1..n_estimators: lấy mẫu Bootstrap (X_boot, y_boot).
        # 2. Xây cây quyết định mà tại mỗi nút chỉ xét ngẫu nhiên m_try đặc trưng (ví dụ floor(sqrt(d))).
        # 3. Nếu self.oob_score=True, tích lũy phiếu bầu của cây m lên các mẫu oob_idx và tính độ chính xác OOB.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán nhãn lớp bằng bầu chọn đa số (hoặc trung bình xác suất lá) trên toàn bộ rừng cây.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Thu thập dự đoán từ mọi cây trong self.trees_.
        # 2. Lấy nhãn có tần suất cao nhất cho từng mẫu x.
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


# Mô hình Random Forest cho hồi quy giảm phương sai bằng trung bình hóa nhiều cây CART ít tương quan.
class RandomForestRegressor:
    # Khởi tạo số cây, giới hạn sâu, số đặc trưng con (mặc định d/3) và cờ OOB.
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, max_features="third", oob_score=False, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.oob_score = oob_score
        self.random_state = random_state
        self.trees_ = []
        self.oob_score_ = None

    # Huấn luyện rừng cây hồi quy trên các tập Bootstrap và tính R^2 OOB nếu được bật.
    def fit(self, X, y):
        # Hướng dẫn:
        # 1. Tương tự RandomForestClassifier nhưng dùng cây hồi quy MSE và m_try = max(1, d // 3).
        # 2. Nếu self.oob_score=True, tính trung bình dự đoán OOB cho từng mẫu và tính hệ số R^2.
        raise NotImplementedError("Hãy tự cài đặt hàm fit tại đây")

    # Dự đoán đầu ra liên tục bằng trung bình cộng dự đoán của toàn bộ n_estimators cây.
    def predict(self, X):
        # Hướng dẫn:
        # 1. Tính np.mean([tree.predict(X) for tree in self.trees_], axis=0).
        raise NotImplementedError("Hãy tự cài đặt hàm predict tại đây")


if __name__ == "__main__":
    print(RandomForestClassifier(), RandomForestRegressor())
